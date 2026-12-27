use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

pub(super) trait Finite {
    fn is_finite(&self) -> bool;
}

impl Finite for f32 {
    fn is_finite(&self) -> bool {
        f32::is_finite(*self)
    }
}

impl<const N: usize> Finite for [f32; N] {
    fn is_finite(&self) -> bool {
        self.iter().all(|value| value.is_finite())
    }
}

const NON_FINITE: &str = "material parameters must contain only finite floats";

pub(super) fn serialize<T: Finite + Serialize, S: Serializer>(
    value: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if !value.is_finite() {
        return Err(ser::Error::custom(NON_FINITE));
    }
    value.serialize(serializer)
}

pub(super) fn deserialize<'de, T: Finite + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    let value = T::deserialize(deserializer)?;
    if !value.is_finite() {
        return Err(de::Error::custom(NON_FINITE));
    }
    Ok(value)
}
