"""Pydantic models for structured Gemini recipe responses."""

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Ingredient(BaseModel):
    name: str = Field(description="Ingredient name only")
    quantity: str = Field(description="Explicit quantity scaled to the requested servings")
    available: bool = Field(description="Whether this ingredient is in the user's fridge or pantry")
    substitute: Optional[str] = Field(
        default=None,
        description="A practical substitute, required when available is false",
    )


class Recipe(BaseModel):
    name: str
    cuisine: str
    servings: int = Field(ge=1, le=100)
    total_time_minutes: int = Field(ge=1, le=600)
    match_score: int = Field(ge=0, le=100)
    ingredients: list[Ingredient] = Field(min_length=1)
    why_this_fits: str
    steps: list[str] = Field(min_length=1)
    source_name: str = Field(default="", description="Name of the retrieved source recipe")
    source_url: str = Field(default="", description="URL of the retrieved source recipe")
    image_url: str = Field(default="", description="Recipe image URL from the retrieved source")

    @field_validator("ingredients")
    @classmethod
    def limit_missing_ingredients(cls, ingredients: list[Ingredient]) -> list[Ingredient]:
        missing = [item for item in ingredients if not item.available]
        if len(missing) > 2:
            raise ValueError("A recipe may have at most two missing ingredients")
        if any(not item.substitute for item in missing):
            raise ValueError("Each missing ingredient needs a substitute")
        return ingredients


class RecipeSuggestions(BaseModel):
    recipes: list[Recipe] = Field(min_length=3, max_length=3)
