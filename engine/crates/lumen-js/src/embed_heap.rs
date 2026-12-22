//! Garbage collection for a host that keeps references of its own into the heap and has its own
//! idea of which of them count, such as the layer under Servo.

use crate::interpreter::Interp;
use crate::value::Value;

/// The host's part of a collection. The calls come in the order of the methods, and none of them
/// may run script or make an object.
pub trait HostHeap {
    /// Visit every reference to an object that the host owns. On its own, such a reference does
    /// not keep the object.
    fn references(&mut self, visit: &mut dyn FnMut(&Value));
    /// Visit the objects that the host needs in any case.
    fn roots(&mut self, visit: &mut dyn FnMut(&Value));
    /// The object with this identity is kept: visit the objects that the host needs with it.
    fn trace(&mut self, object: usize, visit: &mut dyn FnMut(&Value));
    /// The object with this identity goes away, and the host has to drop its references to it. The
    /// object itself is still whole.
    fn free(&mut self, object: usize);
    /// The collection is over.
    fn done(&mut self);
}

impl Interp {
    /// Install the host's part of garbage collection. Its calls come on the thread of the engine,
    /// even if a generator that runs elsewhere starts the collection.
    pub fn set_host_heap(&mut self, heap: Box<dyn HostHeap>) {
        self.host_heap = Some(heap);
        // Few functions need those other threads then.
        self.eager_coroutines = true;
    }
}
