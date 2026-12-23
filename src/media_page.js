// Servo shows a video or sound that is opened by its address as a small player on a white page. This
// makes it fill the window, as in other browsers, and starts it.
if (/^(audio|video)\//.test(document.contentType) && top === window) {
    addEventListener('DOMContentLoaded', () => {
        const player = document.querySelector('body > video, body > audio');
        if (!player) return;
        const style = document.createElement('style');
        style.textContent = `
            body { margin: 0; height: 100vh; display: flex; align-items: center;
                   justify-content: center; background: #0e0f12; }
            video { width: 100%; height: 100%; object-fit: contain; }
            audio { width: min(600px, 90%); }`;
        document.head.append(style);
        player.play().catch(() => {});
    });
}
