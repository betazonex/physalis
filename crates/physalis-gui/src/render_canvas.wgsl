struct Display {
    // Physical-pixel origin and extent of the rendered image in the window.
    image_rect: vec4<f32>,
    // Exposure in stops and whether the target performs the sRGB transfer.
    settings: vec4<f32>,
    marker: vec4<f32>,
    // Comparison mode, wipe position, difference gain and window scale factor.
    comparison: vec4<f32>,
}

@group(0) @binding(0) var<uniform> display: Display;
@group(1) @binding(0) var live_hdr: texture_2d<f32>;
@group(1) @binding(1) var snapshot_hdr: texture_2d<f32>;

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

fn load_hdr(image: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
    let size = textureDimensions(image);
    let texel = min(vec2<u32>(uv * vec2<f32>(size)), size - vec2(1u));
    // Each source uses its own dimensions. Unfilterable float bindings work on
    // downlevel adapters, including DX12 WARP.
    return textureLoad(image, vec2<i32>(texel), 0).rgb;
}

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (position.xy - display.image_rect.xy) / display.image_rect.zw;
    if any(uv < vec2(0.0)) || any(uv >= vec2(1.0)) {
        discard;
    }

    let mode = display.comparison.x;
    let wipe = display.comparison.y;
    let target_is_srgb = display.settings.y != 0.0;
    if mode == 2.0 {
        let distance = abs(uv.x - wipe) * display.image_rect.z / display.comparison.w;
        if distance < 2.0 {
            let color = select(vec3(0.05), vec3(0.85, 0.96, 0.93), distance < 0.8);
            return vec4(palette_rgb(color, target_is_srgb), 1.0);
        }
    }

    if display.marker.w != 0.0 {
        let d = abs(position.xy - display.marker.xy) / display.marker.z;
        let arm = max(d.x, d.y);
        let cross = min(d.x, d.y);
        if cross < 2.0 && arm < 10.0 {
            let bright = cross < 0.9 && arm < 9.0;
            let marker_rgb = select(vec3(0.02), vec3(0.97, 0.91, 0.48), bright);
            return vec4(palette_rgb(marker_rgb, target_is_srgb), 1.0);
        }
    }
    var rgb: vec3<f32>;
    var gain = 1.0;
    if mode == 1.0 || (mode == 2.0 && uv.x < wipe) {
        rgb = load_hdr(snapshot_hdr, uv);
    } else {
        rgb = load_hdr(live_hdr, uv);
        if mode == 3.0 {
            rgb = abs(load_hdr(snapshot_hdr, uv) - rgb);
            gain = display.comparison.z;
        }
    }
    rgb = max(rgb, vec3(0.0));
    // Avoid using a huge radiance as the denominator, since GPU division
    // can flush its subnormal reciprocal to zero.
    // Scaling the knee is equivalent to applying gain in HDR without overflow.
    let knee = vec3(exp2(-display.settings.x) / gain);
    let low = min(rgb, knee);
    let high = max(rgb, knee);
    let linear = select(low / (knee + low), 1.0 / (1.0 + knee / high), rgb > knee);
    if target_is_srgb {
        return vec4(linear, 1.0);
    }
    return vec4(srgb_oetf(linear), 1.0);
}
