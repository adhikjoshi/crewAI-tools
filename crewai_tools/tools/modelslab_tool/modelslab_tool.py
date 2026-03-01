import time
from typing import List, Optional, Type

import requests
from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field

_MODELSLAB_TEXT2IMG_URL = "https://modelslab.com/api/v6/images/text2img"
_MODELSLAB_FETCH_URL = "https://modelslab.com/api/v6/images/fetch/{request_id}"


class ModelsLabImageGenSchema(BaseModel):
    """Input for ModelsLab Image Generation Tool."""

    prompt: str = Field(
        description="Text description of the image to generate using ModelsLab."
    )
    negative_prompt: Optional[str] = Field(
        default="blurry, low quality, watermark, distorted",
        description="What to exclude from the generated image.",
    )


class ModelsLabImageGenTool(BaseTool):
    """Generates images using the ModelsLab API.

    Supports Flux, SDXL, Stable Diffusion 3.5, and 100+ community models.
    API key is read from the MODELSLAB_API_KEY environment variable.
    """

    name: str = "ModelsLab Image Generation Tool"
    description: str = (
        "Generates images using ModelsLab AI. Supports Flux, SDXL, "
        "Stable Diffusion 3.5, and 100+ community models. "
        "Returns the URL of the generated image."
    )
    args_schema: Type[BaseModel] = ModelsLabImageGenSchema

    model_id: str = "flux"
    size: str = "1024x1024"
    poll_interval: int = 5
    poll_timeout: int = 300

    env_vars: List[EnvVar] = [
        EnvVar(
            name="MODELSLAB_API_KEY",
            description="API key for ModelsLab (https://modelslab.com)",
            required=True,
        ),
    ]

    def _run(self, prompt: str, negative_prompt: str = "blurry, low quality, watermark, distorted", **kwargs) -> str:
        import os

        api_key = os.environ.get("MODELSLAB_API_KEY", "")
        if not api_key:
            return "Error: MODELSLAB_API_KEY environment variable is not set."

        dims = self.size.split("x")
        width = int(dims[0]) if len(dims) == 2 else 1024
        height = int(dims[1]) if len(dims) == 2 else 1024

        payload = {
            "key": api_key,
            "model_id": self.model_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "samples": 1,
            "num_inference_steps": 30,
            "safety_checker": "no",
            "enhance_prompt": "yes",
        }

        try:
            response = requests.post(
                _MODELSLAB_TEXT2IMG_URL,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            return f"Error calling ModelsLab API: {e}"

        if data.get("status") == "error":
            return f"ModelsLab error: {data.get('message', 'Unknown error')}"

        if data.get("status") == "processing":
            request_id = str(data.get("id", ""))
            if not request_id:
                return "Error: ModelsLab returned processing without request ID"
            data = self._poll_until_ready(api_key, request_id)
            if data is None:
                return f"Error: ModelsLab generation timed out after {self.poll_timeout}s"
            if data.get("status") == "error":
                return f"ModelsLab error: {data.get('message', 'Unknown error')}"

        output = data.get("output", [])
        if not output:
            return "Error: ModelsLab returned no image output"

        return str(output[0])

    def _poll_until_ready(self, api_key: str, request_id: str) -> dict | None:
        """Poll the ModelsLab fetch endpoint until image is ready."""
        fetch_url = _MODELSLAB_FETCH_URL.format(request_id=request_id)
        fetch_payload = {"key": api_key}
        deadline = time.time() + self.poll_timeout

        while time.time() < deadline:
            time.sleep(self.poll_interval)
            try:
                resp = requests.post(
                    fetch_url,
                    json=fetch_payload,
                    headers={"Content-Type": "application/json"},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                if data.get("status") in ("success", "error"):
                    return data
            except Exception:
                continue

        return None
