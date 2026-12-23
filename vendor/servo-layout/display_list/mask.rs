/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

//! Support for `mask-image` and its companion properties.
//!
//! WebRender can clip a stacking context with an image, but it only reads the first channel
//! of that image. This is why every mask is first turned into an image with only one channel,
//! which holds how much of the element shows through. A single image that isn't repeated is
//! positioned by WebRender. Everything else (repeated images, gradients, several layers) is
//! painted here into one image that covers the masked box.
//!
//! The clip must only ever be used for a stacking context, even if the box consists of nothing but
//! a background color. WebRender panics if it finds an image mask on anything else.

use std::sync::Arc;

use euclid::{Size2D, UnknownUnit};
use net_traits::image_cache::{Image as CachedImage, PendingImageId, VectorImage};
use paint_api::{CrossProcessPaintApi, SerializableImageData};
use pixels::{PixelFormat, RasterImage};
use rustc_hash::FxHashMap;
use servo_base::generic_channel::GenericSharedMemory;
use servo_base::id::ScrollTreeNodeId;
use servo_url::ServoUrl;
use style::computed_values::mask_clip::single_value::T as Clip;
use style::computed_values::mask_composite::single_value::T as Composite;
use style::computed_values::mask_mode::single_value::T as Mode;
use style::computed_values::mask_origin::single_value::T as Origin;
use style::dom::OpaqueNode;
use style::properties::ComputedValues;
use style::values::computed::image::Image;
use url::Position;
use webrender_api::units::{DeviceIntSize, LayoutPoint, LayoutRect, LayoutSize, LayoutVector2D};
use webrender_api::{
    ClipChainId, ColorF, ExtendMode, FillRule, ImageDescriptor, ImageDescriptorFlags, ImageFormat,
    ImageKey, ImageMask,
};

use super::background::{LayerTiles, get_cyclic, layout_tiles};
use super::gradient::{self, WebRenderGradient};
use super::{BuilderForBoxFragment, DisplayListBuilder};
use crate::context::{ImageResolver, ResolveImageError, ResolvedImage};
use crate::replaced::NaturalSizes;

/// The number of display lists after which an unused mask image is thrown away. This isn't
/// done right away, because WebRender might still draw a frame of an earlier display list and
/// because masks that change with `:hover` or in an animation tend to come back.
const DISPLAY_LISTS_TO_KEEP_UNUSED_IMAGES: u64 = 16;

/// The most pixels that a mask painted by us can have. Larger ones are painted at a lower
/// resolution and scaled up by WebRender.
const MAX_PAINTED_PIXELS: f32 = 2048.0 * 1024.0;

/// How many times larger than the masked box a gradient can be to be painted as a whole.
const MAX_TILE_SCALE: f32 = 16.0;

/// Identifies a mask image by the bits of everything that went into it.
type MaskImageCacheKey = Vec<u32>;

/// The mask images which a layout has sent to WebRender.
pub(crate) struct MaskImageCache {
    paint_api: CrossProcessPaintApi,
    /// The address of the document, used to recognize references to its own elements.
    document_url: ServoUrl,
    images: FxHashMap<MaskImageCacheKey, CachedMaskImage>,
    /// The size in which each vector image was last seen.
    last_vector_image_sizes: FxHashMap<PendingImageId, DeviceIntSize>,
    /// The number of display lists which have been built so far.
    display_list_count: u64,
}

#[derive(Clone, Copy)]
struct CachedMaskImage {
    image_key: ImageKey,
    size: PixelSize,
    last_used: u64,
}

impl MaskImageCache {
    pub(crate) fn new(paint_api: CrossProcessPaintApi, document_url: ServoUrl) -> Self {
        Self {
            paint_api,
            document_url,
            images: Default::default(),
            last_vector_image_sizes: Default::default(),
            display_list_count: 0,
        }
    }

    /// Must be called after every display list to give up the images which are no longer used.
    pub(crate) fn finish_display_list(&mut self) {
        self.display_list_count += 1;
        let (paint_api, display_list_count) = (&self.paint_api, self.display_list_count);
        self.images.retain(|_, image| {
            let keep = image.last_used + DISPLAY_LISTS_TO_KEEP_UNUSED_IMAGES > display_list_count;
            if !keep {
                paint_api.delete_image(image.image_key);
            }
            keep
        });
    }

    /// Get a mask for `rect`, painting its image only if this wasn't done before.
    ///
    /// If `extend_edges` is set, the mask reaches a little further than `rect`. WebRender
    /// smooths the edges of a rotated mask, but not in a way that hides what is next to them,
    /// so they have to be outside of the area that is clipped to `rect`.
    fn get_or_paint(
        &mut self,
        mut key: MaskImageCacheKey,
        rect: LayoutRect,
        extend_edges: bool,
        image_resolver: &ImageResolver,
        paint: impl FnOnce() -> Option<Coverage>,
    ) -> Option<ImageMask> {
        key.push(extend_edges as u32);
        let image = match self.images.get_mut(&key) {
            Some(image) => {
                image.last_used = self.display_list_count;
                *image
            },
            None => {
                let mut coverage = paint()?;
                if extend_edges {
                    coverage = coverage.extend_edges();
                }
                let image = self.add_image(image_resolver, coverage)?;
                self.images.insert(key, image);
                image
            },
        };
        let rect = match extend_edges {
            true => rect.inflate(
                rect.width() / (image.size.width - 2) as f32,
                rect.height() / (image.size.height - 2) as f32,
            ),
            false => rect,
        };
        Some(ImageMask {
            image: image.image_key,
            rect,
        })
    }

    /// Send a new image to WebRender.
    fn add_image(
        &self,
        image_resolver: &ImageResolver,
        coverage: Coverage,
    ) -> Option<CachedMaskImage> {
        let image_key = image_resolver.image_cache.get_image_key()?;
        self.paint_api.add_image(
            image_key,
            ImageDescriptor::new(
                coverage.size.width as i32,
                coverage.size.height as i32,
                ImageFormat::R8,
                ImageDescriptorFlags::empty(),
            ),
            SerializableImageData::Raw(GenericSharedMemory::from_vec(coverage.bytes)),
            false, /* is_animated_image */
        );
        Some(CachedMaskImage {
            image_key,
            size: coverage.size,
            last_used: self.display_list_count,
        })
    }
}

impl Drop for MaskImageCache {
    fn drop(&mut self) {
        for image in self.images.values() {
            self.paint_api.delete_image(image.image_key);
        }
    }
}

type PixelSize = Size2D<usize, UnknownUnit>;

/// An image with one byte for each pixel. 0 hides the element and 255 shows it.
struct Coverage {
    size: PixelSize,
    bytes: Vec<u8>,
}

/// What a single layer of a mask is made of.
#[derive(Clone)]
enum LayerContent {
    /// The image wasn't loaded (yet), or it is empty. It counts as transparent black.
    Nothing,
    Image(Arc<RasterImage>),
    /// A gradient and its stops, each with an offset and the coverage there.
    Gradient(WebRenderGradient, Vec<(f32, f32)>),
    /// The same coverage everywhere.
    Constant(f32),
}

struct MaskLayer {
    content: LayerContent,
    painting_area: LayoutRect,
    tiles: LayerTiles,
    luminance: bool,
    composite: Composite,
}

impl DisplayListBuilder<'_> {
    /// Add a clip chain for the `mask-image` of a box to the display list. Returns
    /// `parent` if the box isn't masked.
    pub(super) fn add_clip_chain_for_mask(
        &mut self,
        fragment_builder: &BuilderForBoxFragment,
        scroll_tree_node_id: ScrollTreeNodeId,
        parent: Option<ClipChainId>,
    ) -> Option<ClipChainId> {
        let spatial_id = self.spatial_id(scroll_tree_node_id);
        let style = fragment_builder.fragment.style();
        let node = fragment_builder.fragment.base.tag.map(|tag| tag.node);
        let images = &style.get_svg().mask_image.0;
        let layers: Vec<_> = images
            .iter()
            .enumerate()
            .filter_map(|(index, image)| {
                self.resolve_mask_layer(fragment_builder, style, node, index, image)
            })
            .collect();
        if layers.is_empty() {
            return parent;
        }

        let is_rotated = {
            let transform = self
                .paint_info
                .scroll_tree
                .cumulative_node_to_root_transform(scroll_tree_node_id);
            let transform = transform.to_transform();
            let any = |values: [f32; 2]| values.iter().any(|value| value.abs() > 1e-5);
            // Turning by 90 degrees keeps the edges straight.
            any([transform.m14, transform.m24]) ||
                (any([transform.m12, transform.m21]) && any([transform.m11, transform.m22]))
        };
        let clips = match self.image_mask_for_layers(&layers, is_rotated) {
            Some((image_mask, painting_area)) => {
                let image_clip = self.wr().define_clip_image_mask(
                    spatial_id,
                    image_mask,
                    &[],
                    FillRule::Nonzero,
                );
                vec![
                    self.wr().define_clip_rect(spatial_id, painting_area),
                    image_clip,
                ]
            },
            // Nothing of the element is visible.
            None => vec![self.wr().define_clip_rect(spatial_id, LayoutRect::zero())],
        };
        Some(self.wr().define_clip_chain(parent, clips))
    }

    /// Returns `None` if this layer should be ignored.
    fn resolve_mask_layer(
        &mut self,
        fragment_builder: &BuilderForBoxFragment,
        style: &ComputedValues,
        node: Option<OpaqueNode>,
        index: usize,
        image: &Image,
    ) -> Option<MaskLayer> {
        let svg = style.get_svg();
        let painting_area = match get_cyclic(&svg.mask_clip.0, index) {
            Clip::ContentBox => *fragment_builder.content_rect(),
            Clip::PaddingBox => *fragment_builder.padding_rect(),
            _ => fragment_builder.border_rect,
        };
        let positioning_area = match get_cyclic(&svg.mask_origin.0, index) {
            Origin::ContentBox => *fragment_builder.content_rect(),
            Origin::PaddingBox => *fragment_builder.padding_rect(),
            Origin::BorderBox => fragment_builder.border_rect,
        };

        let mut layer = MaskLayer {
            content: LayerContent::Nothing,
            painting_area,
            tiles: LayerTiles {
                bounds: LayoutRect::zero(),
                tile_size: LayoutSize::zero(),
                tile_spacing: LayoutSize::zero(),
                repeat: false,
            },
            luminance: *get_cyclic(&svg.mask_mode.0, index) == Mode::Luminance,
            composite: *get_cyclic(&svg.mask_composite.0, index),
        };

        if self.is_unsupported_mask_reference(image) {
            return None;
        }
        let resolved_image = match self.image_resolver.resolve_image(node, image) {
            Ok(resolved_image) => resolved_image,
            Err(ResolveImageError::NotImplementedYet) => return None,
            // From <https://drafts.fxtf.org/css-masking-1/#the-mask-image>:
            // > A mask reference that is an empty image (zero width or zero height), that fails to
            // > download, that is not a reference to a mask element, that is non-existent, or that
            // > cannot be displayed (e.g. because it is not in a supported image format) still
            // > counts as an image layer of transparent black.
            Err(_) => return Some(layer),
        };

        let natural_sizes = match &resolved_image {
            ResolvedImage::Image { size, .. } => {
                NaturalSizes::from_width_and_height(size.width, size.height)
            },
            _ => NaturalSizes::empty(),
        };
        let Some(tiles) = layout_tiles(
            painting_area,
            positioning_area,
            get_cyclic(&svg.mask_size.0, index),
            get_cyclic(&svg.mask_repeat.0, index),
            get_cyclic(&svg.mask_position_x.0, index),
            get_cyclic(&svg.mask_position_y.0, index),
            natural_sizes,
        ) else {
            return Some(layer);
        };
        layer.tiles = tiles;
        if painting_area.is_empty() || !layer.tiles.tile_size.is_finite() {
            return Some(layer);
        }

        layer.content = match resolved_image {
            ResolvedImage::Gradient(gradient) => {
                let (gradient, stops) = gradient::resolve(style, gradient, layer.tiles.tile_size);
                let stops = stops
                    .iter()
                    .map(|stop| (stop.offset, coverage_of_color(stop.color, layer.luminance)))
                    .collect();
                LayerContent::Gradient(gradient, stops)
            },
            ResolvedImage::Color(color) => LayerContent::Constant(coverage_of_color(
                super::rgba(style.resolve_color(color)),
                layer.luminance,
            )),
            ResolvedImage::Image { image, .. } => match image {
                // The cache needs the key of an image to tell it from others.
                CachedImage::Raster(image) if image.id.is_none() => LayerContent::Nothing,
                CachedImage::Raster(image) => LayerContent::Image(image),
                CachedImage::Vector(image) => {
                    let size = self.tile_size_in_device_pixels(&layer);
                    node.and_then(|node| self.rasterize_vector_image(&image, size, node))
                        .map_or(LayerContent::Nothing, |image| {
                            LayerContent::Image(Arc::new(image))
                        })
                },
            },
        };
        Some(layer)
    }

    /// Get the pixels of a vector image. Until those for `size` are ready, this gives the ones for
    /// the last size, so that the element doesn't flicker while its size changes.
    fn rasterize_vector_image(
        &mut self,
        image: &VectorImage,
        size: DeviceIntSize,
        node: OpaqueNode,
    ) -> Option<RasterImage> {
        let last_sizes = &mut self.mask_image_cache.last_vector_image_sizes;
        let rasterize = |size| {
            self.image_resolver
                .rasterize_vector_image(image.id, size, node, image.svg_id)
        };
        if let Some(raster_image) = rasterize(size) {
            last_sizes.insert(image.id, size);
            return Some(raster_image);
        }
        last_sizes.get(&image.id).copied().and_then(rasterize)
    }

    /// Whether this is a reference to a `<mask>` element, which isn't supported. The element
    /// is shown without this mask then, because it would vanish for good otherwise.
    fn is_unsupported_mask_reference(&self, image: &Image) -> bool {
        let Image::Url(url) = image else {
            return false;
        };
        let Some(url) = url.url() else {
            return false;
        };
        let document_url = &self.mask_image_cache.document_url;
        url.fragment().is_some() &&
            url[..Position::AfterQuery] == document_url.as_url()[..Position::AfterQuery]
    }

    fn tile_size_in_device_pixels(&self, layer: &MaskLayer) -> DeviceIntSize {
        let scale = self.device_pixel_ratio.get();
        Size2D::new(
            (layer.tiles.tile_size.width * scale).round().max(1.0),
            (layer.tiles.tile_size.height * scale).round().max(1.0),
        )
        .to_i32()
    }

    /// Get the image that masks the box and the area outside of which everything is
    /// hidden. Returns `None` if all of the box is hidden.
    fn image_mask_for_layers(
        &mut self,
        layers: &[MaskLayer],
        is_rotated: bool,
    ) -> Option<(ImageMask, LayoutRect)> {
        if layers
            .iter()
            .all(|layer| matches!(layer.content, LayerContent::Nothing))
        {
            return None;
        }

        if let [layer] = layers &&
            let LayerContent::Image(image) = &layer.content &&
            let Some(rect) = layer.only_visible_tile()
        {
            let size = self.tile_size_in_device_pixels(layer);
            let mut key = Vec::new();
            layer.append_content_to_key(&mut key);
            key.extend([size.width as u32, size.height as u32]);
            let mask = self.mask_image_cache.get_or_paint(
                key,
                rect,
                is_rotated,
                &self.image_resolver,
                || Coverage::new(image, layer.luminance, size.to_usize().cast_unit()),
            )?;
            return Some((mask, layer.painting_area.intersection(&rect)?));
        }

        // If there is only one tile, paint just that. This way, the image stays the same while
        // the tile is moved in an animation.
        if let [layer] = layers &&
            let Some(tile) = layer.only_visible_tile() &&
            tile.area() <= layer.painting_area.area() * MAX_TILE_SCALE
        {
            let visible_area = layer.painting_area.intersection(&tile)?;
            let layer = MaskLayer {
                content: layer.content.clone(),
                painting_area: tile,
                tiles: LayerTiles {
                    bounds: tile,
                    repeat: false,
                    ..layer.tiles
                },
                ..*layer
            };
            let mask = self.paint_mask(&[layer], tile, is_rotated)?;
            return Some((mask, visible_area));
        }

        let area = layers
            .iter()
            .map(|layer| layer.painting_area)
            .reduce(|area, other| area.union(&other))
            .filter(|area| !area.is_empty())?;
        Some((self.paint_mask(layers, area, is_rotated)?, area))
    }

    /// Paint all layers into one image for `area`.
    fn paint_mask(
        &mut self,
        layers: &[MaskLayer],
        area: LayoutRect,
        is_rotated: bool,
    ) -> Option<ImageMask> {
        let device_pixel_ratio = self.device_pixel_ratio.get();
        let device_pixels = area.width() * area.height() * device_pixel_ratio.powi(2);
        let scale = device_pixel_ratio * (MAX_PAINTED_PIXELS / device_pixels).sqrt().min(1.0);
        let length_in_pixels = |length: f32, is_uniform: bool| match is_uniform {
            // WebRender stretches this one pixel over the whole area.
            true => 1,
            false => (length * scale).round().clamp(1.0, 8192.0) as usize,
        };
        let size = PixelSize::new(
            length_in_pixels(
                area.width(),
                layers.iter().all(|layer| layer.is_uniform_in_x(&area)),
            ),
            length_in_pixels(
                area.height(),
                layers.iter().all(|layer| layer.is_uniform_in_y(&area)),
            ),
        );

        let mut key = vec![size.width as u32, size.height as u32];
        for layer in layers {
            layer.append_content_to_key(&mut key);
            layer.append_geometry_to_key(&area, &mut key);
        }
        self.mask_image_cache
            .get_or_paint(key, area, is_rotated, &self.image_resolver, || {
                Some(paint_layers(layers, &area, size, scale))
            })
    }
}

impl MaskLayer {
    /// If only one of the tiles can be seen, get where it is.
    fn only_visible_tile(&self) -> Option<LayoutRect> {
        // Positions are rounded to app units, so a tile that is meant to fill the box can be
        // off by a little.
        const TOLERANCE: f32 = 0.1;

        let LayerTiles {
            bounds,
            tile_size,
            tile_spacing,
            repeat,
        } = &self.tiles;
        let first_tile = LayoutRect::from_origin_and_size(bounds.min, *tile_size);
        if !repeat {
            return Some(first_tile);
        }

        let visible = self.painting_area.intersection(bounds)?;
        let stride = *tile_size + *tile_spacing;
        let from_first_tile = visible.center() - bounds.min;
        let tile = first_tile.translate(LayoutVector2D::new(
            (from_first_tile.x / stride.width).floor() * stride.width,
            (from_first_tile.y / stride.height).floor() * stride.height,
        ));
        tile.inflate(TOLERANCE, TOLERANCE)
            .contains_box(&visible)
            .then_some(tile)
    }

    /// Whether this layer is the same everywhere along the horizontal axis of `area`.
    fn is_uniform_in_x(&self, area: &LayoutRect) -> bool {
        let covers = |rect: &LayoutRect| rect.min.x <= area.min.x && rect.max.x >= area.max.x;
        match &self.content {
            LayerContent::Nothing => return true,
            LayerContent::Constant(..) => {},
            LayerContent::Gradient(WebRenderGradient::Linear(gradient), _)
                if (gradient.end_point.x - gradient.start_point.x).abs() < 0.001 => {},
            LayerContent::Gradient(..) | LayerContent::Image(..) => return false,
        }
        self.tiles.tile_spacing.width == 0.0 &&
            covers(&self.painting_area) &&
            covers(&self.tiles.bounds)
    }

    /// Whether this layer is the same everywhere along the vertical axis of `area`.
    fn is_uniform_in_y(&self, area: &LayoutRect) -> bool {
        let covers = |rect: &LayoutRect| rect.min.y <= area.min.y && rect.max.y >= area.max.y;
        match &self.content {
            LayerContent::Nothing => return true,
            LayerContent::Constant(..) => {},
            LayerContent::Gradient(WebRenderGradient::Linear(gradient), _)
                if (gradient.end_point.y - gradient.start_point.y).abs() < 0.001 => {},
            LayerContent::Gradient(..) | LayerContent::Image(..) => return false,
        }
        self.tiles.tile_spacing.height == 0.0 &&
            covers(&self.painting_area) &&
            covers(&self.tiles.bounds)
    }

    fn append_content_to_key(&self, key: &mut MaskImageCacheKey) {
        key.push(self.luminance as u32);
        match &self.content {
            LayerContent::Nothing => key.push(0),
            LayerContent::Constant(coverage) => key.extend([1, coverage.to_bits()]),
            LayerContent::Image(image) => {
                let id = image.id.unwrap_or(ImageKey::DUMMY);
                key.extend([2, id.0.0, id.1]);
            },
            LayerContent::Gradient(gradient, stops) => {
                let (kind, extend_mode, numbers) = match gradient {
                    WebRenderGradient::Linear(gradient) => (
                        3,
                        gradient.extend_mode,
                        [
                            gradient.start_point.x,
                            gradient.start_point.y,
                            gradient.end_point.x,
                            gradient.end_point.y,
                            0.0,
                            0.0,
                        ],
                    ),
                    WebRenderGradient::Radial(gradient) => (
                        4,
                        gradient.extend_mode,
                        [
                            gradient.center.x,
                            gradient.center.y,
                            gradient.radius.width,
                            gradient.radius.height,
                            gradient.start_offset,
                            gradient.end_offset,
                        ],
                    ),
                    WebRenderGradient::Conic(gradient) => (
                        5,
                        gradient.extend_mode,
                        [
                            gradient.center.x,
                            gradient.center.y,
                            gradient.angle,
                            gradient.start_offset,
                            gradient.end_offset,
                            0.0,
                        ],
                    ),
                };
                key.extend([
                    kind,
                    (extend_mode == ExtendMode::Repeat) as u32,
                    stops.len() as u32,
                ]);
                key.extend(numbers.map(f32::to_bits));
                key.extend(
                    stops
                        .iter()
                        .flat_map(|(offset, coverage)| [offset.to_bits(), coverage.to_bits()]),
                );
            },
        }
    }

    /// Everything is relative to `area`, so that boxes which look the same share an image.
    fn append_geometry_to_key(&self, area: &LayoutRect, key: &mut MaskImageCacheKey) {
        let origin = area.min.to_vector();
        for rect in [self.painting_area, self.tiles.bounds] {
            let rect = rect.translate(-origin);
            key.extend([rect.min.x, rect.min.y, rect.max.x, rect.max.y].map(f32::to_bits));
        }
        for size in [self.tiles.tile_size, self.tiles.tile_spacing] {
            key.extend([size.width, size.height].map(f32::to_bits));
        }
        key.push(match self.composite {
            Composite::Add => 0,
            Composite::Subtract => 1,
            Composite::Intersect => 2,
            Composite::Exclude => 3,
        });
    }

    /// Call `composite` with the index and the coverage of every pixel of an image over `area`.
    fn paint(
        &self,
        area: &LayoutRect,
        size: PixelSize,
        scale: f32,
        mut composite: impl FnMut(usize, f32),
    ) {
        let image = match &self.content {
            LayerContent::Image(image) => {
                let tile_size = self.tiles.tile_size * scale;
                let tile_size = PixelSize::new(
                    tile_size.width.round().max(1.0) as usize,
                    tile_size.height.round().max(1.0) as usize,
                );
                Coverage::new(image, self.luminance, tile_size)
            },
            _ => None,
        };

        // The position inside of a tile for each of the pixels along one axis, or `None` where
        // there isn't any tile.
        let positions = |length: usize,
                         area: (f32, f32),
                         clip: (f32, f32),
                         bounds: (f32, f32),
                         tile_size: f32,
                         tile_spacing: f32|
         -> Vec<Option<f32>> {
            let pixel_size = (area.1 - area.0) / length as f32;
            (0..length)
                .map(|index| {
                    let position = area.0 + (index as f32 + 0.5) * pixel_size;
                    let is_inside = |range: (f32, f32)| position >= range.0 && position < range.1;
                    if !is_inside(clip) || !is_inside(bounds) {
                        return None;
                    }
                    let position = (position - bounds.0) % (tile_size + tile_spacing);
                    (position < tile_size).then_some(position)
                })
                .collect()
        };
        let LayerTiles {
            bounds,
            tile_size,
            tile_spacing,
            ..
        } = &self.tiles;
        let clip = &self.painting_area;
        let xs = positions(
            size.width,
            (area.min.x, area.max.x),
            (clip.min.x, clip.max.x),
            (bounds.min.x, bounds.max.x),
            tile_size.width,
            tile_spacing.width,
        );
        let ys = positions(
            size.height,
            (area.min.y, area.max.y),
            (clip.min.y, clip.max.y),
            (bounds.min.y, bounds.max.y),
            tile_size.height,
            tile_spacing.height,
        );

        for (row, y) in ys.iter().enumerate() {
            for (column, x) in xs.iter().enumerate() {
                let coverage = match (x, y) {
                    (Some(x), Some(y)) => match (&self.content, &image) {
                        (LayerContent::Constant(coverage), _) => *coverage,
                        (LayerContent::Gradient(gradient, stops), _) => {
                            coverage_of_gradient(gradient, stops, LayoutPoint::new(*x, *y))
                        },
                        (LayerContent::Image(_), Some(image)) => {
                            image.sample(x / tile_size.width, y / tile_size.height)
                        },
                        _ => 0.0,
                    },
                    _ => 0.0,
                };
                composite(row * size.width + column, coverage);
            }
        }
    }
}

/// Paint all layers into one image which covers `area`.
fn paint_layers(layers: &[MaskLayer], area: &LayoutRect, size: PixelSize, scale: f32) -> Coverage {
    let mut result = vec![0.0; size.area()];
    // The first layer is the topmost one, and each is combined with everything below it.
    for (index, layer) in layers.iter().enumerate().rev() {
        let is_bottom_layer = index == layers.len() - 1;
        layer.paint(area, size, scale, |pixel, coverage| {
            let below = result[pixel];
            result[pixel] = match layer.composite {
                _ if is_bottom_layer => coverage,
                Composite::Add => coverage + below * (1.0 - coverage),
                Composite::Subtract => coverage * (1.0 - below),
                Composite::Intersect => coverage * below,
                Composite::Exclude => coverage * (1.0 - below) + below * (1.0 - coverage),
            };
        });
    }
    Coverage {
        size,
        bytes: result
            .into_iter()
            .map(|coverage| (coverage * 255.0).round() as u8)
            .collect(),
    }
}

/// <https://drafts.fxtf.org/css-masking-1/#MaskValues>
fn coverage_of_color(color: ColorF, luminance: bool) -> f32 {
    let coverage = if luminance {
        color.a * (0.2125 * color.r + 0.7154 * color.g + 0.0721 * color.b)
    } else {
        color.a
    };
    coverage.clamp(0.0, 1.0)
}

fn coverage_of_gradient(
    gradient: &WebRenderGradient,
    stops: &[(f32, f32)],
    point: LayoutPoint,
) -> f32 {
    let between = |offset: f32, start: f32, end: f32| (offset - start) / (end - start);
    let (offset, extend_mode) = match gradient {
        WebRenderGradient::Linear(gradient) => {
            let line = gradient.end_point - gradient.start_point;
            let offset = (point - gradient.start_point).dot(line) / line.square_length();
            (offset, gradient.extend_mode)
        },
        WebRenderGradient::Radial(gradient) => {
            let from_center = point - gradient.center;
            let distance = LayoutVector2D::new(
                from_center.x / gradient.radius.width,
                from_center.y / gradient.radius.height,
            )
            .length();
            (
                between(distance, gradient.start_offset, gradient.end_offset),
                gradient.extend_mode,
            )
        },
        WebRenderGradient::Conic(gradient) => {
            let from_center = point - gradient.center;
            // Zero is at the top, and it goes clockwise.
            let angle = from_center.x.atan2(-from_center.y) - gradient.angle;
            let turns = (angle / std::f32::consts::TAU).rem_euclid(1.0);
            (
                between(turns, gradient.start_offset, gradient.end_offset),
                gradient.extend_mode,
            )
        },
    };

    // All of the stops can be at the same place, which makes the line above have no length.
    let offset = match extend_mode {
        _ if offset.is_nan() => 1.0,
        ExtendMode::Clamp => offset,
        ExtendMode::Repeat => offset.rem_euclid(1.0),
    };
    let next = stops.partition_point(|(stop, _)| *stop <= offset);
    let (Some(before), Some(after)) = (
        next.checked_sub(1).and_then(|index| stops.get(index)),
        stops.get(next),
    ) else {
        // This is before the first or after the last one.
        let nearest = if next == 0 {
            stops.first()
        } else {
            stops.last()
        };
        return nearest.map_or(0.0, |(_, coverage)| *coverage);
    };
    before.1 + (after.1 - before.1) * between(offset, before.0, after.0)
}

impl Coverage {
    /// Get the coverage of the first frame of an image. It is made smaller if it has more pixels
    /// than `target_size`, because WebRender would skip some of them when drawing.
    fn new(image: &RasterImage, luminance: bool, target_size: PixelSize) -> Option<Self> {
        let frame = image.first_frame();
        let size = PixelSize::new(frame.width as usize, frame.height as usize);
        let luminance_of = |red: u8, green: u8, blue: u8| {
            // The colors are premultiplied, so this already includes the alpha channel.
            (0.2125 * red as f32 + 0.7154 * green as f32 + 0.0721 * blue as f32).round() as u8
        };
        let bytes: Vec<u8> = match (image.format, luminance) {
            (PixelFormat::RGBA8 | PixelFormat::BGRA8, false) => {
                frame.bytes.chunks_exact(4).map(|pixel| pixel[3]).collect()
            },
            (PixelFormat::RGBA8, true) => frame
                .bytes
                .chunks_exact(4)
                .map(|pixel| luminance_of(pixel[0], pixel[1], pixel[2]))
                .collect(),
            (PixelFormat::BGRA8, true) => frame
                .bytes
                .chunks_exact(4)
                .map(|pixel| luminance_of(pixel[2], pixel[1], pixel[0]))
                .collect(),
            (PixelFormat::RGB8, true) => frame
                .bytes
                .chunks_exact(3)
                .map(|pixel| luminance_of(pixel[0], pixel[1], pixel[2]))
                .collect(),
            (PixelFormat::RGB8 | PixelFormat::K8, false) => vec![255; size.area()],
            (PixelFormat::K8, true) => frame.bytes.to_vec(),
            (PixelFormat::KA8, _) => frame
                .bytes
                .chunks_exact(2)
                .map(|pixel| match luminance {
                    true => (pixel[0] as u16 * pixel[1] as u16 / 255) as u8,
                    false => pixel[1],
                })
                .collect(),
        };
        if size.is_empty() || bytes.len() != size.area() {
            return None;
        }
        Some(Self { size, bytes }.shrink_to(target_size))
    }

    /// Reduce the number of pixels to that of `target`, each being the average of those it
    /// replaces. This never adds any pixels.
    fn shrink_to(self, target: PixelSize) -> Self {
        let target = self.size.min(target.max(PixelSize::new(1, 1)));
        if target == self.size {
            return self;
        }

        let columns = ShrinkSpan::for_axis(self.size.width, target.width);
        let mut narrow = Vec::with_capacity(target.width * self.size.height);
        for row in self.bytes.chunks_exact(self.size.width) {
            narrow.extend(columns.iter().map(|span| {
                span.average(row[span.start..=span.last].iter().map(|byte| *byte as f32))
            }));
        }

        let mut bytes = Vec::with_capacity(target.area());
        for span in ShrinkSpan::for_axis(self.size.height, target.height) {
            bytes.extend((0..target.width).map(|column| {
                let rows = span.start..=span.last;
                span.average(rows.map(|row| narrow[row * target.width + column]))
                    .round() as u8
            }));
        }
        Self {
            size: target,
            bytes,
        }
    }

    /// Repeat the pixels at the edges once more on every side.
    fn extend_edges(self) -> Self {
        let size = self.size + PixelSize::new(2, 2);
        let mut bytes = Vec::with_capacity(size.area());
        for y in 0..size.height {
            let row = y.saturating_sub(1).min(self.size.height - 1) * self.size.width;
            let row = &self.bytes[row..row + self.size.width];
            bytes.push(row[0]);
            bytes.extend_from_slice(row);
            bytes.push(row[row.len() - 1]);
        }
        Self { size, bytes }
    }

    /// Get the coverage at a position between 0 and 1 in both directions.
    fn sample(&self, x: f32, y: f32) -> f32 {
        let neighbors = |position: f32, length: usize| {
            let position = (position * length as f32 - 0.5).clamp(0.0, (length - 1) as f32);
            let first = position as usize;
            (first, (first + 1).min(length - 1), position.fract())
        };
        let (left, right, x) = neighbors(x, self.size.width);
        let (top, bottom, y) = neighbors(y, self.size.height);
        let pixel = |x: usize, y: usize| self.bytes[y * self.size.width + x] as f32 / 255.0;
        let mix = |start: f32, end: f32, amount: f32| start + (end - start) * amount;
        mix(
            mix(pixel(left, top), pixel(right, top), x),
            mix(pixel(left, bottom), pixel(right, bottom), x),
            y,
        )
    }
}

/// The pixels along one axis that become a single one when an image is made smaller.
struct ShrinkSpan {
    start: usize,
    last: usize,
    /// How much of the first and the last of them counts.
    start_weight: f32,
    last_weight: f32,
}

impl ShrinkSpan {
    fn for_axis(from: usize, to: usize) -> Vec<Self> {
        let ratio = from as f64 / to as f64;
        (0..to)
            .map(|index| {
                let start = index as f64 * ratio;
                let end = (index + 1) as f64 * ratio;
                let first_pixel = (start as usize).min(from - 1);
                let last_pixel = (end.ceil() as usize - 1).clamp(first_pixel, from - 1);
                Self {
                    start: first_pixel,
                    last: last_pixel,
                    start_weight: (first_pixel as f64 + 1.0 - start) as f32,
                    last_weight: (end - last_pixel as f64) as f32,
                }
            })
            .collect()
    }

    fn average(&self, values: impl Iterator<Item = f32>) -> f32 {
        let last = self.last - self.start;
        let (mut sum, mut total_weight) = (0.0, 0.0);
        for (index, value) in values.enumerate() {
            let weight = match index {
                // With only one pixel, both weights are of the same one.
                _ if last == 0 => 1.0,
                0 => self.start_weight,
                _ if index == last => self.last_weight,
                _ => 1.0,
            };
            sum += value * weight;
            total_weight += weight;
        }
        sum / total_weight
    }
}
