"""Pydantic request/response schemas and multipart/base64 image decoding."""
from __future__ import annotations
import base64
import io
import json
import re
from typing import Any, Literal, Optional
from PIL import Image
from pydantic import BaseModel, Field, field_validator


class Filters(BaseModel):
    category: Optional[str] = None
    color: Optional[str] = None
    material: Optional[str] = None
    max_price: Optional[float] = Field(None, ge=0)
    in_stock_only: bool = False
    top_k: int = Field(10, ge=1, le=50)

    @field_validator("max_price", mode="before")
    @classmethod
    def _empty(cls, v):
        return None if v in ("", None, "null") else v

    @field_validator("in_stock_only", mode="before")
    @classmethod
    def _bool(cls, v):
        return str(v).lower() in ("1", "true", "yes", "on") if isinstance(v, str) else bool(v)

    def engine_filters(self) -> dict:
        return self.model_dump(exclude={"top_k"})


class TextSearchRequest(Filters):
    query: str = Field(..., min_length=1)
    model: Literal["siglip", "openclip"] = "siglip"


class ImageSearchRequest(Filters):
    model: Literal["siglip", "openclip"] = "siglip"


class ComposedSearchRequest(Filters):
    modifier_text: str = Field(..., min_length=1)
    fusion_mode: Literal["vlm_guided", "combiner_mlp", "vector_arithmetic"] = "vlm_guided"


class UpsertMetadata(BaseModel):
    sku_id: Optional[str] = None
    title: Optional[str] = None
    description: str = ""
    category: str
    color: str
    material: str = ""
    silhouette: str = ""
    secondary_color: str = ""
    style: str = ""
    pattern: str = "solid"
    price: float = Field(..., ge=0)
    margin: float = Field(0.3, ge=0, le=1)
    in_stock: bool = True

    @field_validator("in_stock", mode="before")
    @classmethod
    def _bool(cls, v):
        return str(v).lower() in ("1", "true", "yes", "on") if isinstance(v, str) else bool(v)


class ApiError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg); self.status = status


def decode_base64_image(data: str) -> Image.Image:
    data = re.sub(r"^data:image/[a-zA-Z+]+;base64,", "", data.strip())
    try:
        return Image.open(io.BytesIO(base64.b64decode(data, validate=False))).convert("RGB")
    except Exception as e:
        raise ApiError(f"could not decode base64 image: {e}")


def extract_payload(request, image_required: bool = True) -> tuple[dict, Optional[Image.Image]]:
    """Merge JSON body / multipart form into one dict and decode the image (file upload OR base64)."""
    payload: dict[str, Any] = {}
    img = None
    if request.is_json:
        payload = dict(request.get_json(silent=True) or {})
    else:
        payload = {k: v for k, v in request.form.items()}
    for jk in ("filters", "metadata"):  # nested JSON accepted as an object or a JSON string
        v = payload.pop(jk, None)
        if isinstance(v, str) and v.strip():
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                raise ApiError(f"'{jk}' is not valid JSON")
        if isinstance(v, dict):
            payload = {**v, **payload} if jk == "filters" else {**payload, **v}
    f = request.files.get("image") or request.files.get("file")
    if f is not None:
        try:
            img = Image.open(f.stream).convert("RGB")
        except Exception as e:
            raise ApiError(f"uploaded file is not a valid image: {e}")
    else:
        b64 = payload.pop("image_base64", None) or (payload.pop("image", None) if isinstance(payload.get("image"), str) else None)
        if b64:
            img = decode_base64_image(b64)
    if image_required and img is None:
        raise ApiError("an image is required: multipart 'image' file or 'image_base64' field")
    return payload, img
