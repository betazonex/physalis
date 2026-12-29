struct View {
    projection: mat4x4<f32>,
    eye: vec4<f32>,
    // Physical-pixel origin and size of the projected raster.
    raster: vec4<f32>,
    // Physical extent in xy and sRGB target flag in z.
    window: vec4<f32>,
    marker: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;

struct LineVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vertex(@location(0) world: vec4<f32>, @location(1) color: vec4<f32>) -> LineVertex {
    let clip = view.projection * vec4(world.xyz - view.eye.xyz, 1.0);
    let scale = view.raster.zw / view.window.xy;
    let center = (2.0 * view.raster.xy + view.raster.zw) / view.window.xy - 1.0;
    let xy = clip.xy * scale + vec2(center.x, -center.y) * clip.w;
    return LineVertex(vec4(xy, clip.zw), color);
}

@fragment
fn fragment(in: LineVertex) -> @location(0) vec4<f32> {
    let local = in.position.xy - view.raster.xy;
    if any(local < vec2(0.0)) || any(local >= view.raster.zw) {
        discard;
    }
    if view.marker.w != 0.0 {
        let d = abs(in.position.xy - view.marker.xy) / view.marker.z;
        if min(d.x, d.y) < 2.0 && max(d.x, d.y) < 10.0 {
            discard;
        }
    }
    return vec4(palette_rgb(in.color.rgb, view.window.z != 0.0), in.color.a);
}
