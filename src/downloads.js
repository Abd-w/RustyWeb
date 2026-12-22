// Servo ignores the `download` attribute of links, and knows no way to save a file that a page made
// itself. This runs in every page, notices such links and tells the browser by way of the console,
// which is the only line that Servo has from a page to its browser. A page could write the same
// lines, but that gives it nothing: it can also start a download by going to a file.
(() => {
    const report = console.debug.bind(console);
    const LARGEST = 100 * 1024 * 1024;

    // Pages often give up the address of a file right after the click. From then on, only this
    // still has the file.
    const files = new Map();
    const wrap = (owner, name, apply) => {
        owner[name] = new Proxy(owner[name], { apply });
    };
    wrap(URL, 'createObjectURL', (create, target, args) => {
        const url = Reflect.apply(create, target, args);
        if (args[0] instanceof Blob) files.set(url, args[0]);
        return url;
    });
    wrap(URL, 'revokeObjectURL', (revoke, target, args) => {
        files.delete(String(args[0]));
        return Reflect.apply(revoke, target, args);
    });

    const send = (name, url) => {
        const line = `rustyweb-save\n${name.replace(/[\r\n]+/g, ' ')}\n${url}`;
        // Without a format of its own, the console would look for one in the text.
        report('%s', line);
    };
    const save = async (url, name) => {
        if (!url.startsWith('blob:')) return send(name, url);
        try {
            const file = files.get(url) ?? await (await fetch(url)).blob();
            if (file.size > LARGEST) return send(name, 'too-large:');
            const reader = new FileReader();
            reader.onload = () => send(name, reader.result);
            reader.onerror = () => send(name, 'unreadable:');
            reader.readAsDataURL(file);
        } catch {
            send(name, 'unreadable:');
        }
    };
    Object.defineProperty(window, Symbol.for('rustyweb save'), { value: save });

    // Scripts set this, and look for it to find out if downloads work at all.
    if (!('download' in HTMLAnchorElement.prototype)) {
        Object.defineProperty(HTMLAnchorElement.prototype, 'download', {
            get() { return this.getAttribute('download') ?? ''; },
            set(name) { this.setAttribute('download', name); },
            configurable: true,
            enumerable: true,
        });
    }

    // Returns whether the link was one for a download. The attribute does not count for files of
    // other websites, as in other browsers.
    const follow = (link) => {
        if (!(link instanceof HTMLAnchorElement) || !link.hasAttribute('download')) return false;
        const own = /^(blob|data):/.test(link.protocol) || link.origin === location.origin;
        if (!link.href || !own) return false;
        save(link.href, link.download);
        return true;
    };
    addEventListener('click', (event) => {
        if (event.defaultPrevented) return;
        const link = event.composedPath().find((node) => node instanceof HTMLAnchorElement);
        if (follow(link)) event.preventDefault();
    });

    // Scripts also click on links that they never put into the page. No listener hears of those.
    const click = (call, target, args) => {
        const isClick = !args.length || args[0]?.type === 'click';
        if (isClick && target instanceof HTMLAnchorElement && !target.isConnected && follow(target))
            return args.length ? true : undefined;
        return Reflect.apply(call, target, args);
    };
    wrap(HTMLElement.prototype, 'click', click);
    wrap(EventTarget.prototype, 'dispatchEvent', click);
})();
