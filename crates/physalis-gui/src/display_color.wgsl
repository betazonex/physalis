// UI palette colors are authored in sRGB. An sRGB target encodes the
// fragment output itself, so it takes linear RGB as input.
fn palette_rgb(srgb: vec3<f32>, target_is_srgb: bool) -> vec3<f32> {
    if !target_is_srgb {
        return srgb;
    }
    return select(
        pow((srgb + 0.055) / 1.055, vec3(2.4)),
        srgb / 12.92,
        srgb <= vec3(0.04045),
    );
}
