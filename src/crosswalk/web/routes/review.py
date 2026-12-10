"""Label review routes for the crosswalk web UI."""

import logging

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse

from ...evaluation.holdout import refuse_excluded
from ..jinja import templates
from ..services import (
    delete_review_label,
    get_labels_for_review,
    reviewable_datasets,
    update_review_label,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/review")


@router.get("")
async def review_page(
    request: Request,
    dataset: str | None = None,
    filter: str = "all",
    page: int = Query(0, ge=0),
):
    """Render the label review page.

    Args:
        request: FastAPI request
        dataset: Optional dataset ID to load
        filter: Filter by label type (all, match, no_match, unsure)
        page: Zero-based page number
    """
    # The feature-study holdout and the reserved datasets are never offered or shown.
    datasets = reviewable_datasets()
    labels = []
    total = 0
    page_size = 50
    error = None

    if dataset:
        try:
            refuse_excluded([dataset])
        except ValueError as exc:
            error = str(exc)
    if dataset and error is None:
        try:
            labels, total = get_labels_for_review(
                dataset, filter_type=filter, page=page, page_size=page_size
            )
        except Exception:
            logger.exception("Failed to load labels for review: %s", dataset)

    has_more = (page + 1) * page_size < total

    context = {
        "mode": "review",
        "datasets": datasets,
        "dataset": dataset,
        "filter": filter,
        "labels": labels,
        "total": total,
        "page": page,
        "page_size": page_size,
        "has_more": has_more,
        "error": error,
    }
    return templates.TemplateResponse(request, "review/page.html", context)


@router.put("/{gers_id}/{target_id}")
async def update_label(
    request: Request,
    gers_id: str,
    target_id: str,
    dataset: str = Form(...),
    label: str = Form(...),
):
    """Update a label and return updated card fragment.

    Args:
        request: FastAPI request
        gers_id: Overture reference segment ID
        target_id: Target segment ID
        dataset: Dataset ID
        label: New label value (match, no_match, unsure)
    """
    try:
        success = update_review_label(dataset, gers_id, target_id, label)
    except ValueError as exc:
        return HTMLResponse(str(exc), status_code=403)

    if not success:
        logger.warning("Label not found for update: %s / %s", gers_id, target_id)

    # Re-fetch just this label's page to find it
    # Use a targeted search: get all labels and find the one we updated
    from ..services import get_labeler_name

    updated = {
        "gers_id": gers_id,
        "target_id": target_id,
        "label": label,
        "labeler": get_labeler_name(),
        "ref_name_raw": "",
        "target_name_raw": "",
        "original_confidence": None,
    }

    context = {
        "label": updated,
        "dataset": dataset,
    }
    return templates.TemplateResponse(request, "review/card.html", context)


@router.delete("/{gers_id}/{target_id}")
async def delete_label(
    request: Request,
    gers_id: str,
    target_id: str,
    dataset: str = Form(...),
):
    """Delete a label and return empty response (HTMX removes the element).

    Args:
        request: FastAPI request
        gers_id: Overture reference segment ID
        target_id: Target segment ID
        dataset: Dataset ID
    """
    try:
        success = delete_review_label(dataset, gers_id, target_id)
    except ValueError as exc:
        return HTMLResponse(str(exc), status_code=403)

    if not success:
        logger.warning("Label not found for delete: %s / %s", gers_id, target_id)

    return HTMLResponse("")
