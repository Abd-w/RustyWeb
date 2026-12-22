// Runs in every page before its own scripts, and marks those that a website has shut out from the
// rest of it, for example because somebody else wrote them. Their address does not tell, and a page
// can change everything else that does, but not this mark.
if (origin === 'null') Object.defineProperty(document, 'rustyweb shut out', { value: true });
