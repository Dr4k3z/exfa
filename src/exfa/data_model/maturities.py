from datetime import date as Date
from uuid import UUID

from pydantic import Field

from .products import Product
from .utils import DataModel, compute_option_uuid


class Maturity(DataModel):
    product: Product
    maturity_date: Date

    maturity_id: UUID = Field(
        default_factory=lambda data: compute_option_uuid(
            "maturity", str(data["product"].product_id), data["maturity_date"].isoformat()
        )
    )

    @property
    def product_id(self) -> UUID:
        return self.product.product_id
