from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_session, require
from src.api.schemas import DepartmentIn, DepartmentOut, PageOut, UserOut, UserUpdate
from src.core.constants import Permission, UserRole
from src.core.exceptions import ConflictError, PermissionDeniedError
from src.core.policy import Principal
from src.database.models import Department, User
from src.repositories.repos import DepartmentRepository, UserRepository
from src.services.audit import audit

router = APIRouter(prefix="/api", tags=["users"])


@router.get("/users", response_model=PageOut)
async def list_users(page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                     _p: Principal = Depends(require(Permission.USERS_READ)),
                     session: AsyncSession = Depends(get_session)):  # fmt: skip
    res = await UserRepository(session).paginate(page=page, size=size, order_by=User.created_at)
    return PageOut(
        items=[UserOut.model_validate(u) for u in res.items],
        total=res.total,
        page=res.page,
        size=res.size,
    )


@router.patch("/users/{user_id}", response_model=UserOut)
async def update_user(user_id: str, body: UserUpdate,
                      p: Principal = Depends(require(Permission.USERS_WRITE)),
                      session: AsyncSession = Depends(get_session)):  # fmt: skip
    repo = UserRepository(session)
    user = await repo.get_or_404(user_id)
    if body.role is not None:
        if body.role is UserRole.SUPER_ADMIN or user.role == UserRole.SUPER_ADMIN.value:
            if p.role is not UserRole.SUPER_ADMIN:
                raise PermissionDeniedError("Only a super admin can manage super admin roles")
        user.role = body.role.value
    if body.is_active is not None:
        if user.id == p.user_id and not body.is_active:
            raise ConflictError("You cannot deactivate yourself")
        user.is_active = body.is_active
    if body.department_id is not None:
        await DepartmentRepository(session).get_or_404(body.department_id)
        user.department_id = body.department_id
    await audit(session, "user.update", actor_id=p.user_id, resource_type="user", resource_id=user.id,
                details=body.model_dump(mode="json", exclude_none=True))  # fmt: skip
    return user


@router.get("/departments", response_model=list[DepartmentOut])
async def list_departments(_p: Principal = Depends(require(Permission.DEPARTMENTS_READ)),
                           session: AsyncSession = Depends(get_session)):  # fmt: skip
    return (await DepartmentRepository(session).paginate(size=100, order_by=Department.name)).items


@router.post("/departments", response_model=DepartmentOut, status_code=201)
async def create_department(body: DepartmentIn, p: Principal = Depends(require(Permission.DEPARTMENTS_WRITE)),
                            session: AsyncSession = Depends(get_session)):  # fmt: skip
    repo = DepartmentRepository(session)
    if await repo.by_name(body.name):
        raise ConflictError("Department already exists")
    dept = await repo.add(Department(name=body.name, description=body.description))
    await audit(
        session,
        "department.create",
        actor_id=p.user_id,
        resource_type="department",
        resource_id=dept.id,
    )
    return dept
