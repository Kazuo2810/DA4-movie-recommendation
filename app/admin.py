"""Administration routes gated by the current Shared Auth admin session."""
from datetime import date, datetime, time, timedelta, timezone
import logging
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool
from psycopg.errors import InsufficientPrivilege

from . import auth

AdminDate = Annotated[date | None, BeforeValidator(lambda value: None if value == '' else value)]

router = APIRouter(tags=["Quản trị"])
NO_STORE = {"Cache-Control": "private, no-store"}
PAGE = Path(__file__).resolve().with_name("admin.html")


async def require_admin(request: Request, user=Depends(auth.current_user)):
    if user.get("is_admin") is not True or not request.cookies.get(COOKIE_NAME):
        raise HTTPException(403, "Chỉ tài khoản quản trị được truy cập.")
    return user


@router.get("/admin", include_in_schema=False)
async def page(request: Request):
    if not request.cookies.get(COOKIE_NAME):
        return RedirectResponse("/login", status_code=303, headers=NO_STORE)
    await require_admin(request, await auth.current_user(request, JSONResponse(None)))
    return FileResponse(PAGE, headers=NO_STORE)


@router.get("/api/admin/users")
async def users(request: Request, search: str = Query("", max_length=80),
                page: int = Query(1, ge=1, le=100000), size: int = Query(20, ge=1, le=100),
                admin=Depends(require_admin)):
    idp, client_id, client_secret = identity_service()
    headers = {"X-Client-ID": client_id, "X-Client-Secret": client_secret,
               "X-Session-Token": request.cookies[COOKIE_NAME]}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(12, connect=4)) as client:
            upstream = await client.get(idp + "/api/admin/users", headers=headers,
                                        params={"search": search.strip(), "page": page, "size": size})
    except httpx.RequestError:
        raise HTTPException(503, "Shared Auth chưa phản hồi.") from None
    if upstream.status_code in (401, 403):
        raise HTTPException(upstream.status_code, "Shared Auth từ chối quyền quản trị.")
    if not upstream.is_success:
        raise HTTPException(502, "Shared Auth chưa trả được danh sách tài khoản.")
    try:
        payload = upstream.json()
        if not isinstance(payload, dict):
            raise ValueError
        items = payload.get("items", payload.get("users"))
        if not isinstance(items, list):
            raise ValueError
        fields = ("id", "username", "name", "created_at", "is_admin", "active")
        items = [{key: item[key] for key in fields if key in item}
                 for item in items if isinstance(item, dict)]
        total = int(payload.get("total", len(items)))
    except (ValueError, TypeError):
        raise HTTPException(502, "Danh sách tài khoản từ Shared Auth không hợp lệ.") from None
    return JSONResponse({"items": items, "total": total, "page": page, "size": size}, headers=NO_STORE)


def date_bounds(start, end):
    if start and end and start > end:
        raise HTTPException(422, "Ngày bắt đầu phải trước hoặc bằng ngày kết thúc.")
    vietnam = timezone(timedelta(hours=7))
    lower = datetime.combine(start, time.min, vietnam) if start else None
    upper = datetime.combine(end, time.max, vietnam) if end else None
    return lower, upper


def browser_write(request):
    if (request.headers.get("X-DA-Admin-Request") != "1"
            or request.headers.get("sec-fetch-site") == "cross-site"):
        raise HTTPException(403, "Yêu cầu thay đổi không hợp lệ.")
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") != public_url():
        raise HTTPException(403, "Origin không được phép.")


from . import database

COOKIE_NAME = auth.COOKIE


def identity_service():
    return auth._settings()[:3]


def public_url():
    return auth._settings()[4]


def connect(request):
    if not database.configured():
        raise HTTPException(503, "CSDL DA4 chưa sẵn sàng.")
    return database.connect()


def can_delete(db):
    return db.execute("SELECT has_table_privilege('public.movie_activity', 'DELETE')").fetchone()[0]


@router.get("/api/admin/logs")
def logs(request: Request, user_id: str = Query("", max_length=255),
         activity: Literal["", "search", "movie", "user", "favorites", "selection"] = "",
         method: Literal["", "hybrid", "adjusted"] = "",
         start: AdminDate = None, end: AdminDate = None, page: int = Query(1, ge=1, le=100000),
         size: int = Query(20, ge=1, le=100), admin=Depends(require_admin)):
    lower, upper = date_bounds(start, end)
    owner = user_id.strip() or None
    kind = activity or None
    filters = """
        FROM movie_activity AS a JOIN da4_users AS u ON a.da4_user_id = u.id
        WHERE (%s::text IS NULL OR u.subject = %s)
          AND (%s::text IS NULL OR a.payload->>'type' = %s)
          AND (%s::text IS NULL OR a.payload->>'method' = %s)
          AND (%s::timestamptz IS NULL OR a.created_at >= %s)
          AND (%s::timestamptz IS NULL OR a.created_at <= %s)
    """
    params = (owner, owner, kind, kind, method or None, method or None, lower, lower, upper, upper)
    with connect(request) as db:
        total = db.execute("SELECT count(*) " + filters, params).fetchone()[0]
        rows = db.execute("""
            SELECT a.da4_user_id, a.event_id, a.created_at, u.subject, a.payload->>'type',
                   left(a.payload->>'label', 300), a.payload->>'method'
        """ + filters + " ORDER BY a.created_at DESC, a.da4_user_id, a.event_id LIMIT %s OFFSET %s",
            (*params, size, (page - 1) * size)).fetchall()
        allowed = can_delete(db)
    items = [{"da4_user_id": local, "event_id": str(event), "created_at": created.isoformat(),
              "user_id": subject, "activity": kind, "label": label, "method": method}
             for local, event, created, subject, kind, label, method in rows]
    return JSONResponse({"items": items, "total": total, "page": page,
                         "size": size, "can_delete": allowed}, headers=NO_STORE)


class LogReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    da4_user_id: int = Field(gt=0)
    event_id: UUID

    def key(self):
        return self.da4_user_id, self.event_id


def delete_selected(db, keys):
    return db.execute("""
        DELETE FROM movie_activity
        USING unnest(%s::bigint[], %s::uuid[]) AS pick(owner, event)
        WHERE movie_activity.da4_user_id = pick.owner AND movie_activity.event_id = pick.event
    """, [list(values) for values in zip(*keys)]).rowcount


class DeleteSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[LogReference] = Field(min_length=1, max_length=100)
    confirm: StrictBool


@router.delete("/api/admin/logs")
def delete_logs(data: DeleteSelection, request: Request, admin=Depends(require_admin)):
    browser_write(request)
    if not data.confirm:
        raise HTTPException(400, "Cần xác nhận xóa lịch sử đã chọn.")
    keys = {item.key() for item in data.items}
    try:
        with connect(request) as db:
            if not can_delete(db):
                raise HTTPException(503, "Role PostgreSQL hiện chỉ có quyền xem lịch sử.")
            deleted = delete_selected(db, keys)
            if deleted != len(keys):
                raise HTTPException(409, "Có bản ghi đã thay đổi. Chưa xóa bản ghi nào.")
    except InsufficientPrivilege:
        raise HTTPException(503, "Role PostgreSQL chưa có quyền xóa lịch sử.") from None
    logging.getLogger(__name__).info("Admin %s deleted %s history rows", admin["id"], deleted)
    return JSONResponse({"deleted": deleted}, headers=NO_STORE)


class DeleteAllHistory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm: StrictBool


@router.delete("/api/admin/logs/all")
def delete_all_history(data: DeleteAllHistory, request: Request, admin=Depends(require_admin)):
    browser_write(request)
    if not data.confirm:
        raise HTTPException(400, "Cần xác nhận xóa toàn bộ lịch sử.")
    try:
        with connect(request) as db:
            deleted = db.execute("DELETE FROM movie_activity").rowcount
    except InsufficientPrivilege:
        raise HTTPException(503, "CSDL chưa sẵn sàng hoặc chưa có quyền xóa lịch sử.") from None
    logging.getLogger(__name__).info("Admin %s cleared all %s account history rows", admin["id"], deleted)
    return JSONResponse({"deleted": deleted}, headers=NO_STORE)
