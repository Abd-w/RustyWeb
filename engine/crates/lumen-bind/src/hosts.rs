//! Host identities at the type level ([`crate::Host::Tag`]): `only(..)` / `skip(..)` on an op or
//! member remove it from the expansion for the other hosts, so its trait bounds (a host's own
//! value or context types) are never required there. A host lumen-bind does not know by name
//! uses [`Other`]: it sees the items without `only(..)`.

/// The JS engine (`lumen`, host name `"js"`).
pub struct Js;
/// The Python engine (`lumen-py`, host name `"py"`).
pub struct Py;
/// The Luau engine (`lumen-luau`, host name `"luau"`).
pub struct Luau;
/// The statically typed Pascal host (host name `"pascal"`).
pub struct Pascal;
/// Any other host.
pub struct Other;
