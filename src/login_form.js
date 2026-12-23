// Fills in login forms and reads them, when the user does something that calls for it. The browser
// calls this function with a job. It runs next to the scripts of the page, which can change
// anything here, so the browser trusts no answer. Only `window`, `top`, `location` and `document`
// are safe from the page, and so is the mark on the document. The first lines need no more.
(job, origin, first, second) => {
    'use strict';
    if (location.origin !== origin || window.top !== window) return 'elsewhere';
    if (document['rustyweb shut out']) return 'elsewhere';

    // Frameworks often put their own `value` on a field to notice changes by scripts. The one that
    // all fields share makes the change look like one by the user.
    const value = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
    const read = (field) => String(value.get.call(field));
    const hint = (field) => [field.getAttribute('autocomplete'), field.name, field.id]
        .join(' ').toLowerCase();
    // A button often turns the password into plain text.
    const isPassword = (field) => field.type === 'password'
        || (field.type === 'text' && /passw|passphrase|pwd|\bpw\b/.test(hint(field))
            && !/hint|remind|question/.test(hint(field)));
    const isName = (field) => ['text', 'email', 'tel'].includes(field.type) && !isPassword(field);
    const isNamed = (field) => /user|login|mail|identifier|account/.test(hint(field));
    const isVisible = (field) => {
        const box = field.getBoundingClientRect();
        return box.width > 0 && box.height > 0
            && getComputedStyle(field).visibility === 'visible';
    };

    let focused = document.activeElement;
    while (focused?.shadowRoot?.activeElement) focused = focused.shadowRoot.activeElement;
    let fields = [...(focused?.getRootNode() ?? document).querySelectorAll('input')];
    if (!fields.some(isPassword)) fields = [...document.querySelectorAll('input')];
    const passwords = fields.filter((field) => isPassword(field) && isVisible(field));
    // A page can have one form to sign in and one to sign up.
    const main = passwords.includes(focused)
        ? focused
        : passwords.find((field) => field.form && field.form === focused?.form)
            ?? passwords.find((field) => field.type === 'password') ?? passwords[0];
    const group = passwords.filter((field) => field.form === main.form);

    // The name is above the password. If the first step of a login asked for it, it can be hidden.
    const findName = () => {
        const above = fields.slice(0, fields.indexOf(group[0]))
            .filter((field) => field.form === main.form);
        const names = above.filter((field) => isName(field) && isVisible(field));
        return names.findLast(isNamed) ?? names.at(-1);
    };
    const hiddenName = () => fields.find((field) => field.form === main.form
        && !isPassword(field) && !isVisible(field) && /user_?name|email|identifier/.test(hint(field))
        && read(field));

    if (job === 'look') {
        // `first` is how long the password was, or null on another website. Without it, a field that
        // shows the password as plain text would look like none.
        if (!main) {
            const isShown = fields.some((field) => read(field).length === first && isVisible(field));
            return isShown ? 'filled' : 'none';
        }
        return group.some((field) => read(field)) ? 'filled' : 'empty';
    }

    if (job === 'read') {
        // `first` and `second` are where the user clicked, or nothing for the Enter key.
        if (first === null) {
            if (!(focused instanceof HTMLInputElement || focused instanceof HTMLButtonElement))
                return null;
        } else {
            let target = document.elementFromPoint(first, second);
            while (target?.shadowRoot) {
                const inner = target.shadowRoot.elementFromPoint?.(first, second);
                if (!inner || inner === target) break;
                target = inner;
            }
            if (!target || target === document.body || target === document.documentElement
                || target.closest('input:not([type=submit], [type=button], [type=image]), '
                    + 'textarea, select, label')) return null;
            const link = target.closest('a[href]');
            if (link && /^https?:/.test(link.href) && !link.getAttribute('href').startsWith('#'))
                return null;
        }
        if (!main) {
            const name = fields.findLast((field) => isName(field) && isNamed(field)
                && isVisible(field) && read(field));
            return name ? [read(name)] : null;
        }
        const name = findName();
        const result = [name && read(name) || (hiddenName() ? read(hiddenName()) : '')];
        for (const field of group) result.push(hint(field), read(field));
        return result;
    }

    if (job === 'fill') {
        const set = (field, text) => {
            value.set.call(field, text);
            field.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
            field.dispatchEvent(new Event('change', { bubbles: true }));
        };
        const open = (field) => !field.disabled && !field.readOnly;
        if (!main) {
            // The first step of a login asks only for the name.
            const name = isName(focused ?? {}) && isVisible(focused)
                ? focused
                : fields.find((field) => isName(field) && isNamed(field) && isVisible(field));
            if (name && open(name) && first) {
                set(name, first);
                return read(name) === first ? 'name' : 'refused';
            }
            return document.querySelector('iframe') ? 'frame' : 'none';
        }
        const isNew = (field) => /new-?_?pass/.test(hint(field));
        // Everybody can read what is in a text field, so it gets the password only if there is no
        // better one.
        const hidden = group.filter((field) => field.type === 'password');
        const target = group.find((field) => /current-password/.test(hint(field)))
            ?? (hidden.length ? hidden : group).find((field) => !isNew(field));
        if (!target) return 'new';
        const name = findName();
        if (name && open(name) && first) set(name, first);
        set(target, second);
        // So that the Enter key sends the form.
        target.focus();
        return read(target) === second ? 'filled' : 'refused';
    }
    return null;
}
