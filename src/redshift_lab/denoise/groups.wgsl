const PATCH = 8;
const SIZE = 64u;
const REACH = 19;
const ACROSS = 39u;
const PLACES = 1521u;
const MOST = 32u;
const NEAR = 10;
const NEAR_ACROSS = 21;
const APART = 16u;
const TOO_FAR = 0xffffffffu;
const HALF_ROOT = 0.70710678118654752;

struct Work {
  width: i32, height: i32,
  first: i32, rows: i32,
  channels: i32, step: i32, most: u32, guided: u32,
  far: f32, limit: f32, boost: f32, none: f32,
  column: u32, row: u32, columns: u32, end: u32,
}

@group(0) @binding(0) var<storage, read> work: Work;
@group(0) @binding(1) var<storage, read> noisy: array<f32>;
@group(0) @binding(2) var<storage, read> guide_: array<f32>;
@group(0) @binding(3) var<storage, read> tables: array<f32>;
@group(0) @binding(4) var<storage, read_write> total: array<f32>;
@group(0) @binding(5) var<storage, read_write> weight: array<f32>;
@group(0) @binding(6) var<storage, read> shared_: array<vec4f>;

var<workgroup> seen: array<f32, 2048>;
var<workgroup> clean: array<f32, 2048>;
var<workgroup> own: array<f32, 64>;
var<workgroup> bins: array<atomic<u32>, 64>;
var<workgroup> marks: array<atomic<u32>, 48>;
var<workgroup> picked: array<vec2i, 32>;
var<workgroup> wanted: u32;
var<workgroup> prefix: u32;
var<workgroup> trust: f32;

fn at(channel: i32, y: i32, x: i32) -> u32 {
  return u32((channel * work.rows + y - work.first) * work.width + x);
}

fn waves(start: u32, step: u32) -> vec4f {
  return vec4f(tables[start], tables[start + step], tables[start + 2 * step], tables[start + 3 * step]);
}

fn noisy_at(i: u32) -> vec4f {
  return vec4f(noisy[i], noisy[i + 1], noisy[i + 2], noisy[i + 3]);
}

fn guide_at(i: u32) -> vec4f {
  return vec4f(guide_[i], guide_[i + 1], guide_[i + 2], guide_[i + 3]);
}

fn seen_at(i: u32, step: u32) -> vec4f {
  return vec4f(seen[i], seen[i + step], seen[i + 2 * step], seen[i + 3 * step]);
}

fn clean_at(i: u32, step: u32) -> vec4f {
  return vec4f(clean[i], clean[i + step], clean[i + 2 * step], clean[i + 3 * step]);
}

fn key_of(place: u32) -> u32 {
  let distance = seen[place];
  if (distance > work.far) {
    return TOO_FAR;
  }
  return u32(distance / work.far * 16777215.0);
}

@compute @workgroup_size(64)
fn filter_group(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) me: u32) {
  let column = work.column + group.x * APART;
  let row = work.row + group.y * APART;
  let bottom = work.height - PATCH;
  let right = work.width - PATCH;
  let y = min(i32(row) * work.step, bottom);
  let x = min(i32(column) * work.step, right);
  let v = me / 8;
  let u = me % 8;

  own[me] = guide_[at(0, y + i32(v), x + i32(u))];
  atomicStore(&bins[me], 0u);
  if (me < 48) {
    atomicStore(&marks[me], 0u);
  }
  workgroupBarrier();
  for (var place = me; place < PLACES; place += SIZE) {
    let j = y + i32(place / ACROSS) - REACH;
    let i = x + i32(place % ACROSS) - REACH;
    var distance = 2 * work.far + 1;
    if (j >= 0 && j <= bottom && i >= 0 && i <= right) {
      distance = 0;
      for (var b = 0; b < PATCH; b++) {
        let begin = at(0, j + b, i);
        for (var a = 0; a < PATCH; a++) {
          let t = own[b * PATCH + a] - guide_[begin + u32(a)];
          distance += t * t;
        }
        if (distance > work.far) {
          break;
        }
      }
    }
    seen[place] = distance;
    if (distance <= work.far) {
      atomicAdd(&bins[0], 1u);
    }
  }
  workgroupBarrier();

  if (me == 0) {
    let few = min(atomicLoad(&bins[0]), work.most);
    wanted = 1u << firstLeadingBit(few);
    prefix = 0;
    atomicStore(&bins[0], 0u);
  }
  let count = workgroupUniformLoad(&wanted);
  for (var shift = 18i; shift >= 0; shift -= 6) {
    let before = workgroupUniformLoad(&prefix);
    for (var place = me; place < PLACES; place += SIZE) {
      let key = key_of(place);
      if (key != TOO_FAR && (key >> u32(shift)) >> 6 == before) {
        atomicAdd(&bins[(key >> u32(shift)) & 63], 1u);
      }
    }
    workgroupBarrier();
    if (me == 0) {
      var bin = 0u;
      for (; bin < 63; bin++) {
        let inside = atomicLoad(&bins[bin]);
        if (inside >= wanted) {
          break;
        }
        wanted -= inside;
      }
      prefix = before << 6 | bin;
      for (var i = 0; i < 64; i++) {
        atomicStore(&bins[i], 0u);
      }
    }
  }
  let last = workgroupUniformLoad(&prefix);
  for (var place = me; place < PLACES; place += SIZE) {
    let key = key_of(place);
    if (key < last) {
      atomicOr(&marks[place / 32], 1u << (place % 32));
    } else if (key == last) {
      atomicOr(&bins[place / 32], 1u << (place % 32));
    }
  }
  workgroupBarrier();
  if (me == 0) {
    var n = 0u;
    for (var word = 0u; word < 48; word++) {
      let equal = atomicLoad(&bins[word]);
      var left = atomicLoad(&marks[word]) | equal;
      while (left != 0) {
        let bit = countTrailingZeros(left);
        left &= left - 1;
        if ((equal >> bit & 1) == 1) {
          if (wanted == 0) {
            continue;
          }
          wanted -= 1;
        }
        let place = word * 32 + bit;
        picked[n] = vec2i(y + i32(place / ACROSS) - REACH, x + i32(place % ACROSS) - REACH);
        n += 1;
      }
    }
  }
  workgroupBarrier();

  let channels = work.channels;
  let usual = shared_[u32(NEAR * NEAR_ACROSS + NEAR) * SIZE + me];
  var same = vec4f();
  var other = vec4f();
  for (var q = 1u; q < count; q++) {
    let here = picked[q];
    for (var p = 0u; p < q; p++) {
      let apart = here - picked[p];
      if (abs(apart.x) <= NEAR && abs(apart.y) <= NEAR) {
        let both = shared_[u32((apart.x + NEAR) * NEAR_ACROSS + apart.y + NEAR) * SIZE + me];
        if ((q < count / 2) == (p < count / 2)) {
          same += both;
        } else {
          other += both;
        }
      }
    }
  }
  let first = usual + (same + other) * (2 / f32(count));
  let second = usual + (same - other) * (2 / f32(count));

  let guided = work.guided == 1;
  let wave_u = array(waves(u * 8, 1), waves(u * 8 + 4, 1));
  let wave_v = array(waves(v * 8, 1), waves(v * 8 + 4, 1));
  let at_v = array(waves(v, 8), waves(v + 32, 8));
  let at_u = array(waves(u, 8), waves(u + 32, 8));
  var line: array<f32, 32>;
  var model: array<f32, 32>;
  var next: array<f32, 32>;
  for (var c = 0; c < channels; c++) {
    for (var q = 0u; q < count; q++) {
      let begin = at(c, picked[q].x + i32(v), picked[q].y);
      seen[q * SIZE + me] = dot(wave_u[0], noisy_at(begin)) + dot(wave_u[1], noisy_at(begin + 4));
      if (guided) {
        clean[q * SIZE + me] = dot(wave_u[0], guide_at(begin)) + dot(wave_u[1], guide_at(begin + 4));
      }
    }
    workgroupBarrier();
    for (var q = 0u; q < count; q++) {
      let begin = q * SIZE + u;
      line[q] = dot(wave_v[0], seen_at(begin, 8)) + dot(wave_v[1], seen_at(begin + 32, 8));
      if (guided) {
        model[q] = dot(wave_v[0], clean_at(begin, 8)) + dot(wave_v[1], clean_at(begin + 32, 8));
      }
    }

    for (var n = count / 2; n > 0; n /= 2) {
      for (var i = 0u; i < n; i++) {
        next[i] = (line[2 * i] + line[2 * i + 1]) * HALF_ROOT;
        next[n + i] = (line[2 * i] - line[2 * i + 1]) * HALF_ROOT;
      }
      for (var i = 0u; i < 2 * n; i++) {
        line[i] = next[i];
      }
      if (guided) {
        for (var i = 0u; i < n; i++) {
          next[i] = (model[2 * i] + model[2 * i + 1]) * HALF_ROOT;
          next[n + i] = (model[2 * i] - model[2 * i + 1]) * HALF_ROOT;
        }
        for (var i = 0u; i < 2 * n; i++) {
          model[i] = next[i];
        }
      }
    }

    var left = 0.0;
    for (var q = 0u; q < count; q++) {
      let here = select(select(usual[c], second[c], q == 1), first[c], q == 0);
      let noise = max(here, 0.02 * usual[c]);
      var keep: f32;
      if (guided) {
        let strength = model[q] * model[q] * work.boost;
        keep = strength / (strength + noise);
      } else {
        keep = select(0.0, 1.0, line[q] * line[q] > work.limit * noise);
      }
      if (q == 0 && me == 0) {
        keep = 1;
      }
      left += keep * keep * noise;
      line[q] *= keep;
    }
    own[me] = left;
    workgroupBarrier();
    if (me == 0) {
      var sum = 0.0;
      for (var i = 0; i < 64; i++) {
        sum += own[i];
      }
      trust = 1 / max(sum, 1e-6);
    }
    let share = workgroupUniformLoad(&trust) * tables[64 + me];

    for (var n = 1u; n < count; n *= 2) {
      for (var i = 0u; i < n; i++) {
        next[2 * i] = (line[i] + line[n + i]) * HALF_ROOT;
        next[2 * i + 1] = (line[i] - line[n + i]) * HALF_ROOT;
      }
      for (var i = 0u; i < 2 * n; i++) {
        line[i] = next[i];
      }
    }
    for (var q = 0u; q < count; q++) {
      seen[q * SIZE + me] = line[q];
    }
    workgroupBarrier();
    for (var q = 0u; q < count; q++) {
      let begin = q * SIZE + u;
      line[q] = dot(at_v[0], seen_at(begin, 8)) + dot(at_v[1], seen_at(begin + 32, 8));
    }
    workgroupBarrier();
    for (var q = 0u; q < count; q++) {
      seen[q * SIZE + me] = line[q];
    }
    workgroupBarrier();
    for (var q = 0u; q < count; q++) {
      let begin = q * SIZE + v * 8;
      let value = dot(at_u[0], seen_at(begin, 1)) + dot(at_u[1], seen_at(begin + 4, 1));
      storageBarrier();
      let to = at(c, picked[q].x + i32(v), picked[q].y + i32(u));
      total[to] += share * value;
      weight[to] += share;
    }
    workgroupBarrier();
  }
}
