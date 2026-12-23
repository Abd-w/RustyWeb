//! The first form of exceptions, `try` and `catch`, written as the form that the standard has now.
//!
//! Compilers still make the first form, and Wasmtime only runs the other one. A block such as
//!
//! ```text
//! try (P -> R)              block $done (P -> R)
//!   BODY                      block $all (P -> exnref)
//! catch $tag                    block $one (P -> tag's values, exnref)
//!   ONE                           try_table (P -> R) (catch_ref $tag $one) (catch_all_ref $all)
//! catch_all                         BODY
//!   ALL                           end
//! end                             br $done
//!                               end
//!                               local.set $exception
//!                               ONE
//!                               br $done
//!                             end
//!                             local.set $exception
//!                             ALL
//!                           end
//! ```
//!
//! becomes the one on its right, and `rethrow` throws the local's exception. `delegate` leaves for a
//! block around the body of the `try` that it names, and throws there.

use std::collections::HashMap;

use wasm_encoder::reencode::{self, Reencode};
use wasm_encoder::{BlockType, Catch, CodeSection, CoreTypeEncoder, FuncType, Function, Instruction, RefType, TypeSection, ValType};
use wasmparser::{CompositeInnerType, FunctionBody, Operator, Parser, Payload, RecGroup, TypeRef, TypeSectionReader};

type Result<T> = std::result::Result<T, reencode::Error>;

/// Write a module without the first form of exceptions.
pub(crate) fn modernize(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut modern = Modern::default();
    modern.look(bytes)?;
    let mut module = wasm_encoder::Module::new();
    modern.parse_core_module(&mut module, Parser::new(0), bytes)?;
    Ok(module.finish())
}

/// What the text of a `try` does not say where it begins.
#[derive(Default)]
struct Try {
    /// The tag of each handler; `None` for `catch_all`.
    catches: Vec<Option<u32>>,
    /// Whether a handler throws its exception again.
    is_rethrown: bool,
    /// Whether a `delegate` inside of the body names it.
    is_named: bool,
    /// Where its own `delegate` leads.
    delegate: Option<Target>,
}

/// Where an exception goes on from.
#[derive(Clone, Copy)]
enum Target {
    /// The body of a `try`, by number.
    Body(usize),
    Caller,
}

#[derive(Default)]
struct Shapes {
    tries: Vec<Try>,
    /// Whether a `delegate` leads out of the function.
    leaves: bool,
}

/// An open block of the original.
#[derive(Clone, Copy)]
struct Frame {
    /// The number of its `try`, and whether a handler of that has begun.
    of_try: Option<(usize, bool)>,
    /// Its label's place among the blocks that are open in the new text.
    label: u32,
}

#[derive(Default)]
struct Modern {
    /// The function types, by index.
    types: Vec<Option<(Vec<ValType>, Vec<ValType>)>>,
    /// The type index of each tag.
    tags: Vec<u32>,
    /// The type index of each function that has a body.
    functions: Vec<u32>,
    shapes: Vec<Shapes>,
    /// The types of the blocks that are added, after those of the module.
    added: HashMap<(Vec<ValType>, Vec<ValType>), u32>,
    order: Vec<(Vec<ValType>, Vec<ValType>)>,
    /// How many bodies are written.
    written: usize,
}

const EXCEPTION: ValType = ValType::Ref(RefType::EXNREF);

/// How many original blocks a label skips.
fn frame_at(frames: &[Frame], label: u32) -> Option<usize> {
    frames.len().checked_sub(label as usize + 1)
}

fn broken() -> reencode::Error {
    reencode::Error::InvalidConstExpr
}

/// The body of the `try` that catches what is thrown at the original label `label`.
fn target(frames: &[Frame], label: u32) -> Result<Target> {
    let at = frame_at(frames, label).ok_or_else(broken)?;
    let found = frames[..=at].iter().rev().find_map(|frame| match frame.of_try {
        Some((number, false)) => Some(Target::Body(number)),
        _ => None,
    });
    Ok(found.unwrap_or(Target::Caller))
}

impl Modern {
    /// Read what has to be known before the first section is written.
    fn look(&mut self, bytes: &[u8]) -> Result<()> {
        for payload in Parser::new(0).parse_all(bytes) {
            match payload? {
                Payload::TypeSection(section) => {
                    for group in section {
                        for ty in group?.into_types() {
                            let ty = match ty.composite_type.inner {
                                CompositeInnerType::Func(ty) => Some((
                                    ty.params().iter().map(|&ty| self.val_type(ty)).collect::<Result<_>>()?,
                                    ty.results().iter().map(|&ty| self.val_type(ty)).collect::<Result<_>>()?,
                                )),
                                _ => None,
                            };
                            self.types.push(ty);
                        }
                    }
                }
                Payload::ImportSection(section) => {
                    for import in section.into_imports() {
                        if let TypeRef::Tag(tag) = import?.ty {
                            self.tags.push(tag.func_type_idx);
                        }
                    }
                }
                Payload::TagSection(section) => {
                    for tag in section {
                        self.tags.push(tag?.func_type_idx);
                    }
                }
                Payload::FunctionSection(section) => {
                    for ty in section {
                        self.functions.push(ty?);
                    }
                }
                Payload::CodeSectionEntry(body) => {
                    let shapes = self.shapes_of(&body)?;
                    self.shapes.push(shapes);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn shapes_of(&mut self, body: &FunctionBody<'_>) -> Result<Shapes> {
        let mut shapes = Shapes::default();
        let plain = Frame { of_try: None, label: 0 };
        let mut frames = vec![plain];
        let mut reader = body.get_operators_reader()?;
        while !reader.eof() {
            match reader.read()? {
                Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } | Operator::TryTable { .. } => frames.push(plain),
                Operator::Try { blockty } => {
                    frames.push(Frame { of_try: Some((shapes.tries.len(), false)), label: 0 });
                    shapes.tries.push(Try::default());
                    // Any of the blocks around the body can need this type.
                    let (parameters, _) = self.signature(blockty)?;
                    self.block(parameters, vec![EXCEPTION]);
                }
                operator @ (Operator::Catch { .. } | Operator::CatchAll) => {
                    let Some(Frame { of_try: Some((number, handles)), .. }) = frames.last_mut() else { return Err(broken()) };
                    *handles = true;
                    let tag = if let Operator::Catch { tag_index } = operator { Some(tag_index) } else { None };
                    shapes.tries[*number].catches.push(tag);
                }
                Operator::Rethrow { relative_depth } => {
                    let at = frame_at(&frames, relative_depth).ok_or_else(broken)?;
                    let Some((number, true)) = frames[at].of_try else { return Err(broken()) };
                    shapes.tries[number].is_rethrown = true;
                }
                Operator::Delegate { relative_depth } => {
                    let Some(Frame { of_try: Some((number, false)), .. }) = frames.pop() else { return Err(broken()) };
                    let target = target(&frames, relative_depth)?;
                    match target {
                        Target::Body(named) => shapes.tries[named].is_named = true,
                        Target::Caller => shapes.leaves = true,
                    }
                    shapes.tries[number].delegate = Some(target);
                }
                Operator::End => {
                    frames.pop();
                }
                _ => {}
            }
        }
        // The types of the handlers' blocks, now that their tags are known.
        let mut reader = body.get_operators_reader()?;
        let mut number = 0;
        while !reader.eof() {
            if let Operator::Try { blockty } = reader.read()? {
                let (parameters, _) = self.signature(blockty)?;
                for &tag in &shapes.tries[number].catches {
                    let values = self.caught(tag)?;
                    self.block(parameters.clone(), values);
                }
                number += 1;
            }
        }
        Ok(shapes)
    }

    fn signature(&mut self, ty: wasmparser::BlockType) -> Result<(Vec<ValType>, Vec<ValType>)> {
        Ok(match ty {
            wasmparser::BlockType::Empty => (Vec::new(), Vec::new()),
            wasmparser::BlockType::Type(ty) => (Vec::new(), vec![self.val_type(ty)?]),
            wasmparser::BlockType::FuncType(at) => self.types.get(at as usize).cloned().flatten().ok_or_else(broken)?,
        })
    }

    /// The values that a handler begins with, and the exception.
    fn caught(&self, tag: Option<u32>) -> Result<Vec<ValType>> {
        let mut values = Vec::new();
        if let Some(tag) = tag {
            let ty = *self.tags.get(tag as usize).ok_or_else(broken)?;
            let (parameters, _) = self.types.get(ty as usize).and_then(Option::as_ref).ok_or_else(broken)?;
            values.extend_from_slice(parameters);
        }
        values.push(EXCEPTION);
        Ok(values)
    }

    /// The type of a block.
    fn block(&mut self, parameters: Vec<ValType>, results: Vec<ValType>) -> BlockType {
        if let ([], [one]) = (&*parameters, &*results) {
            return BlockType::Result(*one);
        }
        let next = (self.types.len() + self.order.len()) as u32;
        let ty = (parameters, results);
        BlockType::FunctionType(*self.added.entry(ty.clone()).or_insert_with(|| {
            self.order.push(ty);
            next
        }))
    }
}

/// A body on its way.
struct Writer {
    function: Function,
    frames: Vec<Frame>,
    /// How many blocks are open in the new text, with the function's own.
    open: u32,
    shapes: Shapes,
    next: usize,
    /// For each `try`: the place of the block around all of it, and of the one for `delegate`.
    done: Vec<u32>,
    named: Vec<u32>,
    /// The local of each `try` whose exception is thrown again.
    locals: Vec<u32>,
}

impl Writer {
    fn write(&mut self, instruction: Instruction<'_>) {
        self.function.instruction(&instruction);
    }

    /// Open a block and return its place.
    fn begin(&mut self, instruction: Instruction<'_>) -> u32 {
        self.write(instruction);
        self.open += 1;
        self.open - 1
    }

    fn end(&mut self) {
        self.write(Instruction::End);
        self.open -= 1;
    }

    /// The label for the open block at `place`.
    fn label(&self, place: u32) -> u32 {
        self.open - 1 - place
    }

    /// The new label for one of the original.
    fn moved(&self, label: u32) -> Result<u32> {
        let at = frame_at(&self.frames, label).ok_or_else(broken)?;
        Ok(self.label(self.frames[at].label))
    }

    fn begin_try(&mut self, modern: &mut Modern, ty: wasmparser::BlockType) -> Result<()> {
        let number = self.next;
        self.next += 1;
        let (parameters, _) = modern.signature(ty)?;
        let ty = modern.block_type(ty)?;
        let (tags, delegate, is_named) = {
            let shape = &self.shapes.tries[number];
            (shape.catches.clone(), shape.delegate, shape.is_named)
        };
        self.done[number] = self.begin(Instruction::Block(ty));
        let mut catches = Vec::new();
        for &tag in tags.iter().rev() {
            let values = modern.caught(tag)?;
            let place = self.begin(Instruction::Block(modern.block(parameters.clone(), values)));
            catches.push((tag, place));
        }
        let mut catches: Vec<Catch> = catches
            .into_iter()
            .rev()
            .map(|(tag, place)| (tag, self.label(place)))
            .map(|(tag, label)| tag.map_or(Catch::AllRef { label }, |tag| Catch::OneRef { tag, label }))
            .collect();
        if let Some(target) = delegate {
            let place = match target {
                Target::Body(named) => self.named[named],
                Target::Caller => 1,
            };
            catches.push(Catch::AllRef { label: self.label(place) });
        }
        let label = self.begin(Instruction::TryTable(ty, catches.into()));
        if is_named {
            self.named[number] = self.begin(Instruction::Block(modern.block(parameters, vec![EXCEPTION])));
        }
        self.frames.push(Frame { of_try: Some((number, false)), label });
        Ok(())
    }

    /// The body of the `try` on top is at its end.
    fn end_body(&mut self) {
        let Some(Frame { of_try: Some((number, _)), label }) = self.frames.last().copied() else { return };
        if self.shapes.tries[number].is_named {
            self.write(Instruction::Br(self.label(label)));
            self.end();
            self.write(Instruction::ThrowRef);
        }
        self.end();
    }

    fn begin_handler(&mut self) -> Result<()> {
        let Some(Frame { of_try: Some((number, handles)), .. }) = self.frames.last().copied() else { return Err(broken()) };
        if !handles {
            self.end_body();
        }
        let done = self.done[number];
        self.write(Instruction::Br(self.label(done)));
        self.end();
        if self.shapes.tries[number].is_rethrown {
            self.write(Instruction::LocalSet(self.locals[number]));
        } else {
            self.write(Instruction::Drop);
        }
        *self.frames.last_mut().ok_or_else(broken)? = Frame { of_try: Some((number, true)), label: done };
        Ok(())
    }

    fn end_frame(&mut self) {
        if let Some(Frame { of_try: Some((_, false)), .. }) = self.frames.last() {
            self.end_body();
        }
        self.frames.pop();
        if self.frames.is_empty() && self.shapes.leaves {
            self.write(Instruction::Return);
            self.end();
            self.write(Instruction::ThrowRef);
        }
        self.end();
    }

    fn operator(&mut self, modern: &mut Modern, operator: Operator<'_>) -> Result<()> {
        let instruction = match operator {
            Operator::Try { blockty } => return self.begin_try(modern, blockty),
            Operator::Catch { .. } | Operator::CatchAll => return self.begin_handler(),
            Operator::End | Operator::Delegate { .. } => {
                self.end_frame();
                return Ok(());
            }
            Operator::Rethrow { relative_depth } => {
                let at = frame_at(&self.frames, relative_depth).ok_or_else(broken)?;
                let (number, _) = self.frames[at].of_try.ok_or_else(broken)?;
                self.write(Instruction::LocalGet(self.locals[number]));
                Instruction::ThrowRef
            }
            Operator::Br { relative_depth } => Instruction::Br(self.moved(relative_depth)?),
            Operator::BrIf { relative_depth } => Instruction::BrIf(self.moved(relative_depth)?),
            Operator::BrOnNull { relative_depth } => Instruction::BrOnNull(self.moved(relative_depth)?),
            Operator::BrOnNonNull { relative_depth } => Instruction::BrOnNonNull(self.moved(relative_depth)?),
            Operator::BrTable { targets } => {
                let labels = targets.targets().map(|label| self.moved(label?)).collect::<Result<Vec<u32>>>()?;
                Instruction::BrTable(labels.into(), self.moved(targets.default())?)
            }
            Operator::BrOnCast { relative_depth, from_ref_type, to_ref_type } => Instruction::BrOnCast {
                relative_depth: self.moved(relative_depth)?,
                from_ref_type: modern.ref_type(from_ref_type)?,
                to_ref_type: modern.ref_type(to_ref_type)?,
            },
            Operator::BrOnCastFail { relative_depth, from_ref_type, to_ref_type } => Instruction::BrOnCastFail {
                relative_depth: self.moved(relative_depth)?,
                from_ref_type: modern.ref_type(from_ref_type)?,
                to_ref_type: modern.ref_type(to_ref_type)?,
            },
            Operator::TryTable { try_table } => {
                let mut catches = Vec::new();
                for catch in &try_table.catches {
                    catches.push(match *catch {
                        wasmparser::Catch::One { tag, label } => Catch::One { tag, label: self.moved(label)? },
                        wasmparser::Catch::OneRef { tag, label } => Catch::OneRef { tag, label: self.moved(label)? },
                        wasmparser::Catch::All { label } => Catch::All { label: self.moved(label)? },
                        wasmparser::Catch::AllRef { label } => Catch::AllRef { label: self.moved(label)? },
                    });
                }
                let label = self.begin(Instruction::TryTable(modern.block_type(try_table.ty)?, catches.into()));
                self.frames.push(Frame { of_try: None, label });
                return Ok(());
            }
            operator => {
                let opens = matches!(operator, Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. });
                let instruction = modern.instruction(operator)?;
                if opens {
                    let label = self.begin(instruction);
                    self.frames.push(Frame { of_try: None, label });
                    return Ok(());
                }
                instruction
            }
        };
        self.write(instruction);
        Ok(())
    }
}

impl Reencode for Modern {
    type Error = std::convert::Infallible;

    fn parse_type_section(&mut self, types: &mut TypeSection, section: TypeSectionReader<'_>) -> Result<()> {
        reencode::utils::parse_type_section(self, types, section)?;
        for (parameters, results) in &self.order {
            types.ty().func_type(&FuncType::new(parameters.iter().copied(), results.iter().copied()));
        }
        Ok(())
    }

    fn parse_recursive_type_group(&mut self, encoder: CoreTypeEncoder<'_>, group: RecGroup) -> Result<()> {
        reencode::utils::parse_recursive_type_group(self, encoder, group)
    }

    fn parse_function_body(&mut self, code: &mut CodeSection, body: FunctionBody<'_>) -> Result<()> {
        let at = self.written;
        self.written += 1;
        let shapes = std::mem::take(&mut self.shapes[at]);
        if shapes.tries.is_empty() {
            return reencode::utils::parse_function_body(self, code, body);
        }
        let ty = self.functions.get(at).and_then(|&ty| self.types.get(ty as usize)?.as_ref()).ok_or_else(broken)?;
        let mut local = ty.0.len() as u32;
        let mut locals = Vec::new();
        for group in body.get_locals_reader()? {
            let (count, ty) = group?;
            local += count;
            locals.push((count, self.val_type(ty)?));
        }
        let first = local;
        let mut of_try = Vec::with_capacity(shapes.tries.len());
        for shape in &shapes.tries {
            of_try.push(local);
            local += u32::from(shape.is_rethrown);
        }
        if local != first {
            locals.push((local - first, EXCEPTION));
        }
        let count = shapes.tries.len();
        let mut writer = Writer {
            function: Function::new(locals),
            frames: vec![Frame { of_try: None, label: 0 }],
            open: 1,
            shapes,
            next: 0,
            done: vec![0; count],
            named: vec![0; count],
            locals: of_try,
        };
        if writer.shapes.leaves {
            writer.begin(Instruction::Block(BlockType::Result(EXCEPTION)));
        }
        let mut reader = body.get_operators_reader()?;
        while !reader.eof() {
            let operator = reader.read()?;
            writer.operator(self, operator)?;
        }
        code.function(&writer.function);
        Ok(())
    }
}
