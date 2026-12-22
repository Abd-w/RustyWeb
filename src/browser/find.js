// Finds text in the page. Servo has no search of its own, tells nobody where text is, and lets a page
// have one selection only. So this selects the current match, which Servo draws exactly, and works
// out from the elements around it how far to scroll. It never changes the page itself.
//
// Text in frames, in shadow trees and in form fields is not found.
(() => {
    const NAME = Symbol.for('rustyweb find');
    if (window[NAME]) return;

    const MOST = 9999;
    // The text of two elements belongs together only if nothing but these is between them.
    const INLINE = new Set(('a abbr acronym b bdi bdo big cite code data del dfn em font i ins kbd ' +
        'label mark nobr q s samp slot small span strike strong sub sup time tt u var wbr').split(' '));
    const UNSEEN = new Set(['script', 'style', 'noscript', 'template', 'textarea', 'option', 'title',
        'iframe', 'object', 'audio', 'video', 'canvas']);
    const BREAK = '\0';

    // All text nodes, where each starts in `text`, and all of their text in one string.
    let nodes = [], starts = [], text = '', stale = true;
    // The pairs of start and end of the matches, and the place of the current one.
    let matches = [], current = -1, more = false;
    // Where the current match is, which stays true when the page changes elsewhere.
    let anchor = null;
    let watcher = null;

    const blockOf = (element) => {
        while (element && (INLINE.has(element.localName) || element.localName.includes('-')))
            element = element.parentElement;
        return element;
    };

    const read = () => {
        nodes = [];
        starts = [];
        const parts = [];
        let length = 0, parent = null, unseen = false, block = null, broken = false;
        const root = document.body ?? document.documentElement;
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            if (node.nodeType === Node.ELEMENT_NODE) {
                if (!INLINE.has(node.localName) && !node.localName.includes('-')) broken = true;
                continue;
            }
            if (node.parentNode !== parent) {
                parent = node.parentNode;
                unseen = UNSEEN.has(parent.localName);
                const next = blockOf(parent);
                if (next !== block) broken = true;
                block = next;
            }
            if (unseen) continue;
            if (broken) {
                parts.push(BREAK);
                length += 1;
                broken = false;
            }
            nodes.push(node);
            starts.push(length);
            parts.push(node.data);
            length += node.data.length;
        }
        text = parts.join('');
        stale = false;
    };

    // Takes any white space for a space, and curly quotes for straight ones.
    const pattern = (query) => {
        // Pages put these into words, to say where a line can break.
        const hidden = /[\u00ad\u200b]/.test(text) ? '[\\u00ad\\u200b]*' : '';
        const parts = [];
        for (const [letter] of query.trim().matchAll(/\s+|./gsu)) {
            if (/\s/.test(letter)) parts.push('\\s+');
            else if (/['‘’]/.test(letter)) parts.push("['‘’]");
            else if (/["“”„]/.test(letter)) parts.push('["“”„]');
            else parts.push(letter.replace(/[\\^$.*+?()[\]{}|\/]/, '\\$&'));
        }
        return new RegExp(parts.join(hidden), 'giu');
    };

    // The place in `starts` of the text node that has this letter.
    const nodeAt = (offset) => {
        let low = 0, high = starts.length - 1;
        while (low < high) {
            const middle = (low + high + 1) >> 1;
            if (starts[middle] <= offset) low = middle;
            else high = middle - 1;
        }
        return low;
    };

    const isHidden = (element, known) => {
        if (!element) return false;
        let hidden = known.get(element);
        if (hidden === undefined) {
            const parent = element.parentElement;
            hidden = getComputedStyle(element).display === 'none' || isHidden(parent, known) ||
                (parent?.localName === 'details' && !parent.open && element.localName !== 'summary');
            known.set(element, hidden);
        }
        return hidden;
    };

    const collect = (query) => {
        matches = [];
        more = false;
        if (!query.trim()) return;
        const known = new Map();
        const finder = pattern(query);
        for (let match = finder.exec(text); match; match = finder.exec(text)) {
            const element = nodes[nodeAt(match.index)].parentElement;
            if (isHidden(element, known) || getComputedStyle(element).visibility !== 'visible' ||
                (element.localName === 'details' && !element.open)) continue;
            if (matches.length === MOST) {
                more = true;
                break;
            }
            matches.push([match.index, finder.lastIndex]);
        }
    };

    // The first match that ends after this letter.
    const matchAfter = (offset) => {
        let low = 0, high = matches.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (matches[middle][1] > offset) high = middle;
            else low = middle + 1;
        }
        return low < matches.length ? low : 0;
    };

    const place = () => {
        if (anchor) {
            const node = nodes.indexOf(anchor.node);
            if (node >= 0) return matchAfter(starts[node] + anchor.offset);
        }
        if (scrollY <= 0) return 0;
        // The first match that is not above the window. Text mostly goes down the page in order.
        let low = 0, high = matches.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            const element = nodes[nodeAt(matches[middle][0])].parentElement;
            if (element.getBoundingClientRect().bottom > 0) high = middle;
            else low = middle + 1;
        }
        return low < matches.length ? low : 0;
    };

    // About where a letter is, as its top and bottom in the window. The boxes of the elements before
    // and after the text say where it starts and ends. In between, all lines count as equally long.
    const span = (node, offset) => {
        const parent = node.parentElement;
        const boxes = [...parent.getClientRects()];
        if (!boxes.length) return null;
        const line = parseFloat(getComputedStyle(parent).lineHeight) ||
            parseFloat(getComputedStyle(parent).fontSize) * 1.3;
        let top = boxes[0].top, bottom = boxes[boxes.length - 1].bottom;
        const before = [...(node.previousElementSibling?.getClientRects() ?? [])].pop();
        const after = node.nextElementSibling?.getClientRects()[0];
        if (before && before.bottom > top && before.bottom < bottom) top = before.bottom - line;
        if (after && after.top > top && after.top < bottom) bottom = after.top + line;
        const data = node.data;
        let share = offset / Math.max(data.length, 1);
        if (getComputedStyle(parent).whiteSpace.startsWith('pre')) {
            // Here the lines end where the text says so.
            const letters = Math.max(8, boxes[0].width / (line * 0.45));
            let rows = 0, passed = 0, from = 0;
            while (from <= data.length) {
                let end = data.indexOf('\n', from);
                if (end < 0) end = data.length;
                const taken = Math.max(1, Math.ceil((end - from) / letters));
                if (from <= offset) passed = rows + Math.min(taken - 1, (offset - from) / letters);
                rows += taken;
                from = end + 1;
            }
            share = passed / Math.max(rows, 1);
        }
        const middle = top + Math.max(0, bottom - top - line) * share;
        return { top: middle, bottom: middle + line, left: boxes[0].left, right: boxes[0].right };
    };

    // Brings a match to the middle of everything that scrolls, unless it is in view already.
    const scrollTo = (node, offset) => {
        let at = span(node, offset);
        if (!at) return;
        for (let box = node.parentElement; box; box = box.parentElement) {
            if (box === document.documentElement || box === document.body) break;
            const room = box.scrollHeight - box.clientHeight;
            const across = box.scrollWidth - box.clientWidth;
            if (room <= 0 && across <= 0) continue;
            const style = getComputedStyle(box);
            const frame = box.getBoundingClientRect();
            if (room > 0 && style.overflowY !== 'visible' && style.overflowY !== 'clip' &&
                (at.top < frame.top || at.bottom > frame.top + box.clientHeight)) {
                const by = at.top - frame.top - box.clientHeight / 2;
                box.scrollBy({ top: by, behavior: 'instant' });
            }
            if (across > 0 && style.overflowX !== 'visible' && style.overflowX !== 'clip' &&
                (at.left < frame.left || at.left > frame.right)) {
                box.scrollBy({ left: at.left - frame.left - 20, behavior: 'instant' });
            }
            at = span(node, offset) ?? at;
        }
        // Many pages have a bar at the top that covers the text below it.
        if (at.top < 90 || at.bottom > innerHeight - 30)
            scrollBy({ top: at.top - innerHeight / 2.5, behavior: 'instant' });
        if (at.left < 0 || at.left > innerWidth)
            scrollBy({ left: at.left - 20, behavior: 'instant' });
    };

    const show = () => {
        const [start, end] = matches[current];
        const first = nodeAt(start), last = nodeAt(end - 1);
        const node = nodes[first], offset = start - starts[first];
        anchor = { node, offset };
        getSelection()?.setBaseAndExtent(node, offset, nodes[last], end - starts[last]);
        scrollTo(node, offset);
    };

    const answer = () => [current + 1, matches.length, more];

    // Finds `query`, and goes on from the current match in this direction: 0 stays if it still fits.
    const find = (query, step) => {
        if (!watcher) {
            watcher = new MutationObserver(() => { stale = true; });
            watcher.observe(document, { subtree: true, childList: true, characterData: true });
        }
        if (stale) read();
        collect(query);
        if (!matches.length) {
            if (current >= 0) getSelection()?.removeAllRanges();
            current = -1;
            return answer();
        }
        const selected = getSelection();
        if (!anchor && selected?.rangeCount && !selected.isCollapsed) {
            const range = selected.getRangeAt(0);
            anchor = { node: range.startContainer, offset: range.startOffset };
        }
        const known = anchor && nodes.indexOf(anchor.node) >= 0;
        current = place();
        if (known && step) {
            const [letter] = matches[current];
            const node = nodeAt(letter);
            const isHere = nodes[node] === anchor.node && letter - starts[node] === anchor.offset;
            // If the match is gone, its place already has the next one.
            if (step < 0 || isHere) current += step;
            current = (current + matches.length) % matches.length;
        }
        show();
        return answer();
    };

    const close = () => {
        watcher?.disconnect();
        delete window[NAME];
    };

    // Without this, the page would find it when it lists what `window` has.
    Object.defineProperty(window, NAME, { value: { find, close }, configurable: true });
})();
