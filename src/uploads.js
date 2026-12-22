// After the user has chosen a file, Servo still shows "No file chosen" on the page. It writes the name
// only when something else about the field changes, so this changes something for a moment.
addEventListener('input', (event) => {
    const field = event.composedPath()[0];
    if (!(field instanceof HTMLInputElement) || field.type !== 'file') return;
    field.setAttribute('data-rustyweb-file', '');
    field.removeAttribute('data-rustyweb-file');
}, true);
