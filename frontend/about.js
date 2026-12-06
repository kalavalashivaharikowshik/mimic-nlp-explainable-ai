/**
 * About page: fill in live facts about the loaded model from /api/metadata.
 * The page is complete without this script; it only refreshes the numbers.
 */
(() => {
    "use strict";

    function setLive(key, value) {
        document.querySelectorAll(`[data-live="${key}"]`).forEach((node) => {
            node.textContent = value;
        });
    }

    async function loadModelInfo() {
        try {
            const res = await fetch("api/metadata", { cache: "no-store" });
            if (!res.ok) return;
            const meta = await res.json();
            const model = meta.model || {};
            const q = model.quantization;

            if (model.encoder_mb) setLive("encoder_mb", String(model.encoder_mb));
            if (q && typeof q.mean_abs_diff === "number") {
                setLive("mean_pp", (q.mean_abs_diff * 100).toFixed(1));
                setLive("max_pp", (q.max_abs_diff * 100).toFixed(1));
            }

            const box = document.getElementById("liveModel");
            if (model.status === "ready" && model.text_model) {
                const exported = model.exported ? ` · exported ${model.exported.slice(0, 10)}` : "";
                box.textContent =
                    `● Live model: ${model.text_model} · ${model.encoder} (${model.encoder_mb} MB)` +
                    ` · up to ${model.max_length} tokens · threshold ${Math.round(meta.threshold * 100)}%${exported}`;
                box.hidden = false;
            } else if (model.status === "loading") {
                box.textContent = "● The model is loading on the server - try a prediction in a minute.";
                box.hidden = false;
            }
        } catch {
            /* Static content is already complete; ignore network errors. */
        }
    }

    loadModelInfo();
})();
