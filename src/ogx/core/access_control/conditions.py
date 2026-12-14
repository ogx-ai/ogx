# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from typing import Protocol

from pydantic import BaseModel


class User(BaseModel):
    """An authenticated user with a principal identity, optional tenant, and access control attributes."""

    principal: str
    tenant_id: str | None = None
    attributes: dict[str, list[str]] | None = None

    def __init__(self, principal: str, attributes: dict[str, list[str]] | None, *, tenant_id: str | None = None):
        super().__init__(principal=principal, tenant_id=tenant_id, attributes=attributes)


class ProtectedResource:
    """Base class for resources subject to access control.

    Plain class (not a Protocol) so that Pydantic resource models, SQL records,
    and route contexts can inherit it nominally; mypy compares protocol
    attributes invariantly, which the former structural Protocol could not satisfy.
    """

    type: str
    identifier: str
    owner: User | None


class Condition(Protocol):
    """Protocol for access control conditions that evaluate resource-user relationships."""

    def matches(self, resource: ProtectedResource, user: User) -> bool: ...


class UserInOwnersList:
    """Condition that checks if the user has any matching attribute values in the resource owner's attribute list."""

    def __init__(self, name: str):
        self.name = name

    def owners_values(self, resource: ProtectedResource) -> list[str] | None:
        if (
            hasattr(resource, "owner")
            and resource.owner
            and resource.owner.attributes
            and self.name in resource.owner.attributes
        ):
            return resource.owner.attributes[self.name]
        else:
            return None

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        if not _same_tenant_scope(resource, user):
            return False
        defined = self.owners_values(resource)
        if not defined:
            return False
        if not user.attributes or self.name not in user.attributes or not user.attributes[self.name]:
            return False
        user_values = user.attributes[self.name]
        for value in defined:
            if value in user_values:
                return True
        return False

    def __repr__(self) -> str:
        return f"user in owners {self.name}"


class UserNotInOwnersList(UserInOwnersList):
    """Condition that checks if the user does NOT have matching attribute values in the resource owner's attribute list."""

    def __init__(self, name: str):
        super().__init__(name)

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        if has_tenant_scope_mismatch(resource, user):
            return False
        return not super().matches(resource, user)

    def __repr__(self) -> str:
        return f"user not in owners {self.name}"


class UserWithValueInList:
    """Condition that checks if the user has a specific value in a named attribute list."""

    def __init__(self, name: str, value: str):
        self.name = name
        self.value = value

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        if user.attributes and self.name in user.attributes:
            return self.value in user.attributes[self.name]
        print(f"User does not have {self.value} in {self.name}")
        return False

    def __repr__(self) -> str:
        return f"user with {self.value} in {self.name}"


class UserWithValueNotInList(UserWithValueInList):
    """Condition that checks if the user does NOT have a specific value in a named attribute list."""

    def __init__(self, name: str, value: str):
        super().__init__(name, value)

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        return not super().matches(resource, user)

    def __repr__(self) -> str:
        return f"user with {self.value} not in {self.name}"


class UserIsOwner:
    """Condition that checks if the user is the owner of the resource."""

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        return _same_principal_and_tenant(resource, user)

    def __repr__(self) -> str:
        return "user is owner"


class UserIsNotOwner:
    """Condition that checks if the user is NOT the owner of the resource."""

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        if has_tenant_scope_mismatch(resource, user):
            return False
        return not resource.owner or resource.owner.principal != user.principal

    def __repr__(self) -> str:
        return "user is not owner"


class ResourceIsUnowned:
    """Condition that checks if the resource has no owner."""

    def matches(self, resource: ProtectedResource, user: User) -> bool:
        return not resource.owner

    def __repr__(self) -> str:
        return "resource is unowned"


def _same_tenant_scope(resource: ProtectedResource, user: User) -> bool:
    return not has_tenant_scope_mismatch(resource, user)


def has_tenant_scope_mismatch(resource: ProtectedResource, user: User) -> bool:
    if not resource.owner:
        return False
    owner_tenant_id = resource.owner.tenant_id
    user_tenant_id = user.tenant_id
    if not owner_tenant_id or not user_tenant_id:
        return False
    return owner_tenant_id != user_tenant_id


def _same_principal_and_tenant(resource: ProtectedResource, user: User) -> bool:
    if not resource.owner or resource.owner.principal != user.principal:
        return False
    return _same_tenant_scope(resource, user)


def parse_condition(condition: str) -> Condition:
    """Parse a condition string into a Condition object.

    Args:
        condition: A natural language condition string (e.g., 'user is owner', 'user in owners roles').

    Returns:
        A Condition instance matching the parsed expression.

    Raises:
        ValueError: If the condition string is not recognized.
    """
    words = condition.split()
    match words:
        case ["user", "is", "owner"]:
            return UserIsOwner()
        case ["user", "is", "not", "owner"]:
            return UserIsNotOwner()
        case ["user", "with", value, "in", name]:
            return UserWithValueInList(name, value)
        case ["user", "with", value, "not", "in", name]:
            return UserWithValueNotInList(name, value)
        case ["user", "in", "owners", name]:
            return UserInOwnersList(name)
        case ["user", "not", "in", "owners", name]:
            return UserNotInOwnersList(name)
        case ["resource", "is", "unowned"]:
            return ResourceIsUnowned()
        case _:
            raise ValueError(f"Invalid condition: {condition}")


def parse_conditions(conditions: str | list[str]) -> list[Condition]:
    """Parse condition strings into Condition objects.

    Args:
        conditions: A single natural language condition string, or a list of them.

    Returns:
        List of corresponding Condition instances.
    """
    if isinstance(conditions, str):
        conditions = [conditions]
    return [parse_condition(c) for c in conditions]
