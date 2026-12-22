// Servo's own pages for errors say little more than "client error". This turns them into something
// that helps. It runs in pages with the titles of those, and leaves all others alone.
(() => {
    const { title, body } = document;
    const text = body?.textContent.trim() ?? '';
    const start = 'Could not load the requested page: ';
    const isCertificate = title === 'Certificate error' && document.getElementById('bytes') !== null;
    if (!isCertificate && !(title === 'Error loading page' && text.startsWith(start))) return;

    const reason = isCertificate ? body.querySelector('p')?.textContent ?? '' : text.slice(start.length);
    const site = location.host || 'this address';
    const add = (parent, name, text) => {
        const element = document.createElement(name);
        element.textContent = text;
        return parent.appendChild(element);
    };
    const main = document.createElement('main');
    const button = document.createElement('button');
    if (isCertificate) {
        add(main, 'h1', 'This connection is not safe');
        add(main, 'p', `The website did not prove that it is ${site}. Somebody else could read what you `
            + 'send, so RustyWeb did not open it.');
        add(main, 'p', 'If this happens with many websites, check the date and time of your computer.');
        button.textContent = 'Go back';
        button.hidden = history.length < 2;
        button.onclick = () => history.back();
    } else {
        add(main, 'h1', 'This page did not open');
        add(main, 'p', `RustyWeb could not get it from ${site}.`);
        const tips = main.appendChild(document.createElement('ul'));
        add(tips, 'li', 'Check the address for typing mistakes.');
        add(tips, 'li', 'Check your internet connection.');
        add(tips, 'li', 'If other websites work, this one may be down. Try again later.');
        button.textContent = 'Try again';
        button.onclick = () => location.reload();
    }
    main.append(button);
    add(main, 'small', reason);
    add(document.head, 'style', `
        :root { color-scheme: light dark; }
        body { margin: 0; font: 16px/1.5 "Segoe UI", system-ui, sans-serif; background: #f5f6f8; color: #1d2330; }
        main { max-width: 520px; margin: 18vh auto 0; padding: 0 24px; }
        h1 { font-size: 26px; font-weight: 600; margin: 0 0 12px; }
        button { display: block; margin: 24px 0; padding: 10px 18px; font: inherit; color: #fff;
                 background: #b7410e; border: 0; border-radius: 8px; }
        button[hidden] { display: none; }
        small { color: #626b7c; }
        @media (prefers-color-scheme: dark) {
            body { background: #1b1d22; color: #e8eaee; }
            small { color: #9da4b1; }
        }`);
    body.replaceChildren(main);
})();
