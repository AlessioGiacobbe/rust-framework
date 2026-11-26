use std::any::{Any, TypeId, type_name};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// A value of any type, shared.
pub type Erased = Arc<dyn Any + Send + Sync>;

#[derive(Clone, Default)]
pub struct TypeMap(HashMap<TypeId, (&'static str, Erased)>);

impl TypeMap {
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.0.get(&TypeId::of::<T>())?.1.downcast_ref()
    }

    pub(crate) fn names(&self) -> Vec<&'static str> {
        let mut names: Vec<_> = self.0.values().map(|(name, _)| *name).collect();
        names.sort_unstable();

        names
    }

    pub fn insert<T: Send + Sync + 'static>(&mut self, value: T) {
        self.0.insert(TypeId::of::<T>(), (type_name::<T>(), Arc::new(value)));
    }

    /// Inserts a value that something else shares too.
    pub fn insert_shared<T: Send + Sync + 'static>(&mut self, value: Arc<T>) {
        self.0.insert(TypeId::of::<T>(), (type_name::<T>(), value));
    }

    /// Adds every value of `other`, replacing the values of the same types.
    pub fn extend(&mut self, other: Self) {
        self.0.extend(other.0);
    }

    pub fn remove<T: 'static>(&mut self) -> Option<Erased> {
        Some(self.0.remove(&TypeId::of::<T>())?.1)
    }

    pub(crate) fn shared<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        Arc::clone(&self.0.get(&TypeId::of::<T>())?.1).downcast().ok()
    }

    pub(crate) fn make_mut<T: Clone + Send + Sync + 'static>(&mut self) -> Option<&mut T> {
        let (_, value) = self.0.get_mut(&TypeId::of::<T>())?;

        if Arc::get_mut(value).is_none() {
            let copy = value.downcast_ref::<T>()?.clone();
            *value = Arc::new(copy);
        }

        Arc::get_mut(value)?.downcast_mut()
    }
}

impl fmt::Debug for TypeMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.names()).finish()
    }
}
