struct Display {
    // Physical-pixel origin and extent of the rendered image in the window.
    image_rect: vec4<f32>,
    // Exposure in stops and whether the target performs the sRGB transfer.
    settings: vec4<f32>,
    marker: vec4<f32>,
}

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> display: Display;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(positions[index], 0.0, 1.0);
}

fn srgb_oetf(linear: vec3<f32>) -> vec3<f32> {
    return select(
        1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055,
        12.92 * linear,
        linear <= vec3(0.0031308),
    );
}

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (position.xy - display.image_rect.xy) / display.image_rect.zw;
    if any(uv < vec2(0.0)) || any(uv >= vec2(1.0)) {
        discard;
    }

    if display.marker.w != 0.0 {
        let d = abs(position.xy - display.marker.xy) / display.marker.z;
        let arm = max(d.x, d.y);
        let cross = min(d.x, d.y);
        if cross < 2.0 && arm < 10.0 {
            let bright = cross < 0.9 && arm < 9.0;
            let marker_rgb = select(vec3(0.02), vec3(0.97, 0.91, 0.48), bright);
            return vec4(palette_rgb(marker_rgb, display.settings.y != 0.0), 1.0);
        }
    }
    let size = textureDimensions(hdr);
    let texel = min(vec2<u32>(uv * vec2<f32>(size)), size - vec2(1u));
    // An unfilterable float binding works on downlevel adapters, including DX12 WARP.
    let rgb = max(textureLoad(hdr, vec2<i32>(texel), 0).rgb, vec3(0.0));
    // Avoid using a huge radiance as the denominator, since GPU division
    // can flush its subnormal reciprocal to zero.
    let knee = vec3(exp2(-display.settings.x));
    let low = min(rgb, knee);
    let high = max(rgb, knee);
    let linear = select(low / (knee + low), 1.0 / (1.0 + knee / high), rgb > knee);
    if display.settings.y != 0.0 {
        return vec4(linear, 1.0);
    }
    return vec4(srgb_oetf(linear), 1.0);
}
