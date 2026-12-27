use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

use crate::InvalidMaterial;

pub(super) trait UnitRange {
    fn validate(&self) -> Result<(), InvalidMaterial>;
}

impl UnitRange for f32 {
    fn validate(&self) -> Result<(), InvalidMaterial> {
        check(
            *self,
            (0.0..=1.0).contains(self),
            "material parameters must be in [0, 1]",
        )
    }
}

impl<const N: usize> UnitRange for [f32; N] {
    fn validate(&self) -> Result<(), InvalidMaterial> {
        self.iter().try_for_each(UnitRange::validate)
    }
}

fn check(value: f32, in_range: bool, message: &'static str) -> Result<(), InvalidMaterial> {
    if !value.is_finite() {
        Err(InvalidMaterial(
            "material parameters must contain only finite floats",
        ))
    } else if !in_range {
        Err(InvalidMaterial(message))
    } else {
        Ok(())
    }
}

pub(super) fn serialize<T: UnitRange + Serialize, S: Serializer>(
    value: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    value.validate().map_err(ser::Error::custom)?;
    value.serialize(serializer)
}

pub(super) fn deserialize<'de, T: UnitRange + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    let value = T::deserialize(deserializer)?;
    value.validate().map_err(de::Error::custom)?;
    Ok(value)
}

pub(super) mod ior {
    use super::*;

    pub(crate) fn validate(value: f32) -> Result<(), InvalidMaterial> {
        check(value, value > 0.0, "specular IOR must be positive")
    }

    pub(crate) fn serialize<S: Serializer>(value: &f32, serializer: S) -> Result<S::Ok, S::Error> {
        validate(*value).map_err(ser::Error::custom)?;
        value.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
        let value = f32::deserialize(deserializer)?;
        validate(value).map_err(de::Error::custom)?;
        Ok(value)
    }
}
