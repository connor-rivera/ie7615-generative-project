"""Local Gradio demo for the final IE 7615 text-to-image model."""

import logging

import gradio as gr

from src.m3.generate import FINAL_CONFIG, FINAL_LORA, generate, load_model


TITLE = "From Words to Worlds"
LOGGER = logging.getLogger(__name__)
CSS = """
.gradio-container { max-width: 1040px !important; }
#project-title { padding-block: 1.25rem .75rem; }
#project-title h1 {
    font-size: clamp(2rem, 5vw, 3.25rem);
    line-height: 1.05;
    letter-spacing: -.04em;
}
#generation-status { min-height: 1.5rem; }
"""


def generate_image(prompt: str | None, seed_text: str | None = None, progress=gr.Progress(track_tqdm=True)):
    """Run the project's generator and return an image and a short status."""
    if not prompt or not prompt.strip():
        return None, "Enter a prompt to generate an image."

    try:
        seed = int(seed_text) if seed_text and seed_text.strip() else None
    except ValueError:
        return None, "**Invalid seed.** Enter a whole number or leave the field blank."
    if seed is not None and not -(2**63) <= seed < 2**64:
        return None, "**Seed out of range.** Try a smaller whole number."

    if not FINAL_CONFIG.is_file():
        return None, "**Configuration missing.** Restore `results/m3/final_config.json`."
    if not (FINAL_LORA / "pytorch_lora_weights.safetensors").is_file():
        return None, "**Adapter missing.** Restore the final weights under `results/m3/lora/coco_r8/final/`."

    try:
        progress(0, desc="Preparing the model")
        model = load_model()
        if model.pipe.safety_checker is None or model.pipe.feature_extractor is None:
            return None, "**Safety checker unavailable.** Check the base model files and restart the app."

        # Enable Diffusers' progress display so Gradio can track the denoising loop.
        model.pipe.set_progress_bar_config(disable=False, desc="Denoising", leave=False)
        progress(0, desc="Generating image")
        image = generate(prompt, seed=seed)
    except Exception as error:
        LOGGER.exception("Image generation failed")
        if "out of memory" in str(error).lower():
            return None, "**Out of memory.** Close memory-intensive apps and restart the demo."
        if isinstance(error, (OSError, ImportError)):
            return None, "**Could not load the model or a dependency.** Check the README setup and terminal output."
        return None, "**Generation failed.** See the terminal for details."

    used_seed = image.info["seed"]
    blocked = image.info.get("nsfw_flag")
    if blocked is None:
        return None, "**Safety check incomplete.** The image could not be displayed."
    if blocked:
        return None, f"**Image blocked by the safety checker.** Try a different prompt. Seed `{used_seed}`."

    progress(1, desc="Complete")
    return image, f"512 × 512 · Seed `{used_seed}` · {image.info['seconds']:g} s"


with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
    gr.Markdown(f"# {TITLE}\nIE 7615 · Text-to-image demo", elem_id="project-title")
    with gr.Row():
        with gr.Column(scale=4, min_width=290):
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="A quiet bookstore at dusk, lit by warm lamps",
                lines=5,
            )
            seed_input = gr.Textbox(label="Seed (optional)", placeholder="Leave blank for a random seed")
            generate_button = gr.Button("Generate Image", variant="primary")
            status_output = gr.Markdown(elem_id="generation-status")
        with gr.Column(scale=5, min_width=300):
            image_output = gr.Image(label="Generated image", format="png", height=512, interactive=False)

    gr.on(
        [generate_button.click, prompt_input.submit],
        generate_image,
        inputs=[prompt_input, seed_input],
        outputs=[image_output, status_output],
        concurrency_limit=1,
        api_name="generate",
    )

demo.queue()


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        footer_links=[],
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", font=("system-ui", "sans-serif")),
        css=CSS,
    )
