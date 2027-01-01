@group(0) @binding(0) var<storage, read_write> found: array<f32>;
@group(0) @binding(1) var<storage, read_write> data: array<vec4<f32>>;

const TURNS = 1024u;

@compute @workgroup_size(64)
fn compute(@builtin(global_invocation_id) id: vec3<u32>) {
  var a = vec4<f32>(f32(id.x) * 1e-6, 0.1, 0.2, 0.3);
  var b = a.yzwx;
  for (var i = 0u; i < TURNS; i++) {
    a = fma(a, b, vec4<f32>(0.11));
    b = fma(b, a, vec4<f32>(-0.12));
    a = fma(a, b, vec4<f32>(0.13));
    b = fma(b, a, vec4<f32>(-0.14));
    a = fma(a, b, vec4<f32>(0.15));
    b = fma(b, a, vec4<f32>(-0.16));
    a = fma(a, b, vec4<f32>(0.17));
    b = fma(b, a, vec4<f32>(-0.18));
  }
  found[id.x] = dot(a, b);
}

@compute @workgroup_size(64)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
  let count = arrayLength(&data) / (64u * 1024u);
  for (var i = 0u; i < count; i++) {
    let at = id.x * count + i;
    data[at] = vec4<f32>(f32(at) * 1e-6, f32(id.x), f32(i), 1.0);
  }
}

@compute @workgroup_size(64)
fn memory(@builtin(global_invocation_id) id: vec3<u32>) {
  let count = arrayLength(&data) / (64u * 1024u);
  var sum = vec4<f32>(0.0);
  for (var i = 0u; i < count; i++) {
    sum += data[i * 64u * 1024u + id.x];
  }
  found[id.x] = dot(sum, vec4<f32>(1.0));
}
