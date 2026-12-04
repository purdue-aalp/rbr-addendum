#!/usr/bin/env python3
"""Decode and validate the known parts of Blackwell Vulkan RT BVH dumps."""

import argparse
import math
import struct
from collections import Counter
from pathlib import Path


HEADER_SIZE = 0x100
COMPLET_SIZE = 0x80
CHILD_COUNT = 12
TRIANGLE_BLOCK_SIZE = 0x80


def u32(data, off):
    return struct.unpack_from("<I", data, off)[0]


def i32(data, off):
    return struct.unpack_from("<i", data, off)[0]


def u64(data, off):
    return struct.unpack_from("<Q", data, off)[0]


def f32(data, off):
    return struct.unpack_from("<f", data, off)[0]


def round_f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bits_to_f32(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]


def load_env(path):
    values = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def parse_header(data):
    if len(data) < HEADER_SIZE:
        raise ValueError(f"dump is only {len(data)} bytes; need at least {HEADER_SIZE}")
    return {
        "magic": u32(data, 0x00),
        "version": u32(data, 0x04),
        "total_size": u64(data, 0x08),
        "leaf_section": u64(data, 0x10),
        "root_offset": u64(data, 0x20),
        "aux_offset": u64(data, 0x48),
        "complet_count": u64(data, 0x58),
        "header_60": u64(data, 0x60),
        "leaf_block_count": u32(data, 0x68),
        "primitive_count": u32(data, 0x74),
        "primitive_count_copy": u64(data, 0xA8),
        "self_va": u64(data, 0xD0),
    }


def decode_complet(data, off):
    if off + COMPLET_SIZE > len(data):
        raise ValueError(f"complet at 0x{off:x} extends past 0x{len(data):x}")

    # Byte 0 is node metadata; bytes 1..3 are X/Y/Z IEEE exponent fields.
    # Reconstructing a power of two and dividing by 256 matches the 8-bit grid.
    node_info = data[off]
    exponent = {"x": data[off + 1], "y": data[off + 2], "z": data[off + 3]}
    scale = {axis: math.ldexp(1.0, value - 127 - 8) for axis, value in exponent.items()}
    origin = {"x": f32(data, off + 4), "y": f32(data, off + 8), "z": f32(data, off + 12)}

    children = []
    for index in range(CHILD_COUNT):
        child_off = off + 0x20 + index * 8
        raw = data[child_off:child_off + 8]
        q = {
            "x": (raw[0], raw[1]),
            "y": (raw[2], raw[3]),
            "z": (raw[4], raw[5]),
        }
        valid = all(lo <= hi for lo, hi in q.values())
        bounds = None
        if valid:
            bounds = {
                # qhi identifies the final covered grid cell, so its outer
                # plane is qhi+1. This is what makes the bounds conservative.
                axis: (origin[axis] + scale[axis] * q[axis][0],
                       origin[axis] + scale[axis] * (q[axis][1] + 1))
                for axis in ("x", "y", "z")
            }
        children.append({
            "index": index,
            "valid": valid,
            "q": q,
            "bounds": bounds,
            "meta": raw[6:8].hex(),
        })

    header_14 = u32(data, off + 0x14)
    header_1c = u32(data, off + 0x1C)
    return {
        "offset": off,
        "node_info": node_info,
        "exponent": exponent,
        "scale": scale,
        "origin": origin,
        "header_10": u32(data, off + 0x10),
        # In a BLAS leaf complet this is a signed relative leaf-window location.
        # The controlled 16-triangle capture validates off + header_10 as the
        # start consumed by this node. In larger trees, 12-block inspection
        # windows from different complets can overlap.
        "leaf_page_offset": off + i32(data, off + 0x10),
        "header_14": header_14,
        "header_18": u32(data, off + 0x18),
        "header_1c": header_1c,
        "location_code": header_14 >> 24,
        "parent_slot": header_14 >> 28,
        "compact_ordinal": -i32(data, off + 0x18) - 1,
        "terminal_marker": header_1c == 0x7FFFFFFF,
        "children": children,
    }


def decode_triangle_block(data, off):
    if off + TRIANGLE_BLOCK_SIZE > len(data):
        raise ValueError(f"triangle block at 0x{off:x} extends past 0x{len(data):x}")
    block = data[off:off + TRIANGLE_BLOCK_SIZE]
    stream = int.from_bytes(block, "little")
    header = u32(block, 0x7C)
    precision = {
        "x": ((header >> 0) & 0x1F) + 1,
        "y": ((header >> 5) & 0x1F) + 1,
        "z": ((header >> 10) & 0x1F) + 1,
        "metadata": ((header >> 15) & 0x1F) + 1,
    }
    triangle_count = ((header >> 20) & 0x0F) + 1
    shift = (header >> 24) & 0x1F
    mode = (header >> 29) & 0x07
    metadata_anchor = u32(block, 0x78)

    vertex_topology_bits = 2 + (triangle_count - 1) * 14
    vertex_topology_start = 960 - vertex_topology_bits
    vertex_topology = (stream >> vertex_topology_start) & ((1 << vertex_topology_bits) - 1)
    metadata_bits = (triangle_count - 1) * precision["metadata"]
    metadata_start = vertex_topology_start - metadata_bits
    metadata_offsets = ((stream >> metadata_start) & ((1 << metadata_bits) - 1)) if metadata_bits else 0

    triangles = [{
        "alpha": (vertex_topology >> 1) & 1,
        "force_no_cull": vertex_topology & 1,
        "vertex_ids": (0, 1, 2),
        "metadata_offset": metadata_anchor & ((1 << precision["metadata"]) - 1),
        "metadata": metadata_anchor,
    }]
    for index in range(1, triangle_count):
        base = 2 + (index - 1) * 14
        vertex_ids = tuple((vertex_topology >> (base + component * 4)) & 0xF for component in range(3))
        force_no_cull = (vertex_topology >> (base + 12)) & 1
        alpha = (vertex_topology >> (base + 13)) & 1
        md_base = (index - 1) * precision["metadata"]
        metadata_offset = (metadata_offsets >> md_base) & ((1 << precision["metadata"]) - 1)
        metadata_mask = (1 << precision["metadata"]) - 1
        metadata = (metadata_anchor & ~metadata_mask) | metadata_offset
        triangles.append({
            "alpha": alpha,
            "force_no_cull": force_no_cull,
            "vertex_ids": vertex_ids,
            "metadata_offset": metadata_offset,
            "metadata": metadata,
        })

    vertex_count = max(vertex_id for triangle in triangles for vertex_id in triangle["vertex_ids"]) + 1
    anchor_bits = [u32(block, component * 4) for component in range(3)]
    vertices = [tuple(bits_to_f32(value) for value in anchor_bits)]
    cursor = 96
    for _ in range(1, vertex_count):
        decoded = []
        for axis, anchor in zip(("x", "y", "z"), anchor_bits):
            width = precision[axis]
            offset = (stream >> cursor) & ((1 << width) - 1)
            cursor += width
            mask = ((1 << width) - 1) << shift
            value = (anchor & ~mask) | (offset << shift)
            decoded.append(bits_to_f32(value & 0xFFFFFFFF))
        vertices.append(tuple(decoded))

    return {
        "offset": off,
        "mode": mode,
        "precision": precision,
        "triangle_count": triangle_count,
        "shift": shift,
        "metadata_anchor": metadata_anchor,
        "metadata_start": metadata_start,
        "vertex_topology_start": vertex_topology_start,
        "vertex_data_end": cursor,
        "vertices": vertices,
        "triangles": triangles,
        "header": header,
    }


def encode_triangle_block(block):
    stream = 0

    def float_bits(value):
        return struct.unpack("<I", struct.pack("<f", value))[0]

    anchors = [float_bits(value) for value in block["vertices"][0]]
    for component, value in enumerate(anchors):
        stream |= value << (component * 32)

    cursor = 96
    for vertex in block["vertices"][1:]:
        for axis, value, anchor in zip(("x", "y", "z"), vertex, anchors):
            width = block["precision"][axis]
            offset = (float_bits(value) >> block["shift"]) & ((1 << width) - 1)
            stream |= offset << cursor
            cursor += width

    for index, triangle in enumerate(block["triangles"][1:]):
        md_pos = block["metadata_start"] + index * block["precision"]["metadata"]
        stream |= triangle["metadata_offset"] << md_pos

    topology = block["triangles"][0]["force_no_cull"]
    topology |= block["triangles"][0]["alpha"] << 1
    for index, triangle in enumerate(block["triangles"][1:]):
        base = 2 + index * 14
        for component, vertex_id in enumerate(triangle["vertex_ids"]):
            topology |= vertex_id << (base + component * 4)
        topology |= triangle["force_no_cull"] << (base + 12)
        topology |= triangle["alpha"] << (base + 13)
    stream |= topology << block["vertex_topology_start"]
    stream |= block["metadata_anchor"] << 960
    stream |= block["header"] << 992
    return stream.to_bytes(TRIANGLE_BLOCK_SIZE, "little")


def union_bounds(children):
    valid = [child["bounds"] for child in children if child["valid"]]
    if not valid:
        return None
    return {
        axis: (min(bounds[axis][0] for bounds in valid),
               max(bounds[axis][1] for bounds in valid))
        for axis in ("x", "y", "z")
    }


def triangle_bounds(block, triangle):
    vertices = [block["vertices"][vertex_id] for vertex_id in triangle["vertex_ids"]]
    return {
        axis: (min(vertex[axis_index] for vertex in vertices),
               max(vertex[axis_index] for vertex in vertices))
        for axis_index, axis in enumerate(("x", "y", "z"))
    }


def decode_leaf_page(data, header, node):
    """Return mode-1 blocks in a validated 12-block leaf inspection window, if any."""
    page = node["leaf_page_offset"]
    page_end = page + CHILD_COUNT * TRIANGLE_BLOCK_SIZE
    if page < header["leaf_section"] or page_end > len(data):
        return None
    modes = [u32(data, page + index * TRIANGLE_BLOCK_SIZE + 0x7C) >> 29
             for index in range(CHILD_COUNT)]
    blocks = []
    for index, mode in enumerate(modes):
        if mode == 1:
            block = decode_triangle_block(data, page + index * TRIANGLE_BLOCK_SIZE)
            block["page_block_index"] = index
            blocks.append(block)
    return {"offset": page, "modes": modes, "blocks": blocks}


def map_leaf_page_children(node, page):
    """Correlate decoded local triangles with conservatively containing child boxes."""
    mappings = []
    for block in page["blocks"]:
        for local_index, triangle in enumerate(block["triangles"]):
            bounds = triangle_bounds(block, triangle)
            candidates = [child["index"] for child in node["children"]
                          if child["valid"] and contains(child["bounds"], bounds)]
            mappings.append({
                "block_index": block["page_block_index"],
                "local_index": local_index,
                "primitive": triangle["metadata"] & 0x7FFFFFFF,
                "candidate_children": candidates,
            })
    return mappings


def generated_scene_bounds(ntri, env=None):
    env = env or {}
    side = math.ceil(math.sqrt(ntri))
    hit_tri = min((side // 2) * side + side // 2, ntri - 1)
    two_clusters = env.get("SCENE_LAYOUT") == "two_clusters"
    if two_clusters:
        hit_tri = int(env.get("HIT_TRI", ntri // 2), 0)
    triangles = []
    half_extent = round_f32(round_f32(0.5) * round_f32(0.05))
    for index in range(ntri):
        if two_clusters:
            split = (ntri + 1) // 2
            cluster = int(index >= split)
            local = index - split if cluster else index
            cluster_count = ntri - split if cluster else split
            local_side = math.ceil(math.sqrt(cluster_count))
            separation = round_f32(float(env.get("CLUSTER_SEPARATION", 1.0)))
            dx = round_f32(float(env.get(f"CLUSTER{cluster}_DX", 0.0)))
            dy = round_f32(float(env.get(f"CLUSTER{cluster}_DY", 0.0)))
            cx = round_f32(round_f32((-0.5 if not cluster else 0.5) * separation) + dx)
            cx = round_f32(cx + round_f32((local % local_side) * round_f32(0.08)))
            cy = round_f32(dy + round_f32((local // local_side) * round_f32(0.08)))
            center = (cx, cy)
        elif index == hit_tri:
            center = (0.0, 0.0)
        else:
            center = (round_f32((index % side - side // 2) * round_f32(0.08)),
                      round_f32((index // side - side // 2) * round_f32(0.08)))
        cx, cy = center
        triangles.append([
            [round_f32(cx - half_extent), round_f32(cy - half_extent), 0.0],
            [round_f32(cx + half_extent), round_f32(cy - half_extent), 0.0],
            [cx, round_f32(cy + half_extent), 0.0],
        ])
    if ntri == 1:
        triangles[0] = [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]]
    names = (("HIT_V0X", "HIT_V0Y", "HIT_V0Z"),
             ("HIT_V1X", "HIT_V1Y", "HIT_V1Z"),
             ("HIT_V2X", "HIT_V2Y", "HIT_V2Z"))
    for vertex, vertex_names in zip(triangles[hit_tri], names):
        for axis, name in enumerate(vertex_names):
            if name in env:
                vertex[axis] = round_f32(float(env[name]))
    return {
        axis: (min(vertex[axis_index] for triangle in triangles for vertex in triangle),
               max(vertex[axis_index] for triangle in triangles for vertex in triangle))
        for axis_index, axis in enumerate(("x", "y", "z"))
    }


def contains(outer, inner):
    return all(outer[axis][0] <= inner[axis][0] and outer[axis][1] >= inner[axis][1]
               for axis in ("x", "y", "z"))


def pointer_inventory(data, ranges):
    found = []
    for off in range(0, len(data) - 7, 4):
        value = u64(data, off)
        address = value & 0x0000FFFFFFFFFFFF
        for name, base, size in ranges:
            if base <= address < base + size:
                found.append((off, value, name, address - base))
                break
    return found


def fmt_bounds(bounds):
    return " ".join(f"{axis}=[{bounds[axis][0]:.9g},{bounds[axis][1]:.9g}]"
                    for axis in ("x", "y", "z"))


def print_as(name, data, header, ranges, dump_nodes, dump_page_mappings):
    root = header["root_offset"]
    count = header["complet_count"]
    end = root + count * COMPLET_SIZE
    print(f"\n{name}: {len(data)} bytes")
    print(f"  magic=0x{header['magic']:08x} version={header['version']} "
          f"declared_size=0x{header['total_size']:x}")
    print(f"  root=0x{root:x} complets={count} complet_end=0x{end:x} "
          f"leaf_section=0x{header['leaf_section']:x}")
    print(f"  primitives={header['primitive_count']} copy={header['primitive_count_copy']} "
          f"self_va=0x{header['self_va']:x}")
    print(f"  leaf_blocks={header['leaf_block_count']} unknown: +0x60=0x{header['header_60']:x}")

    if header["total_size"] != len(data):
        print(f"  ERROR: declared size differs from file size")
    if root % COMPLET_SIZE:
        print(f"  ERROR: root is not 128-byte aligned")
    if end > len(data):
        print(f"  ERROR: complet array ends beyond the dump")
        complets = []
    else:
        complets = [decode_complet(data, root + index * COMPLET_SIZE) for index in range(count)]

    histogram = Counter(sum(child["valid"] for child in node["children"]) for node in complets)
    print("  valid-child histogram: " + ", ".join(f"{key}:{value}" for key, value in sorted(histogram.items())))
    pointers = pointer_inventory(data, ranges)
    print(f"  relocatable pointers ({len(pointers)}):")
    for off, value, target, target_off in pointers:
        tag = value >> 48
        print(f"    +0x{off:04x}: 0x{value:016x} -> {target}+0x{target_off:x} tag=0x{tag:x}")

    for node in complets[:dump_nodes]:
        node_bounds = union_bounds(node["children"])
        leaf_page = f" leaf_page=0x{node['leaf_page_offset']:x}" if name == "BLAS" else ""
        complet_index = (node["offset"] - root) // COMPLET_SIZE
        continuation = ("terminal" if node["terminal_marker"]
                        else f"children@{complet_index + node['header_1c']}")
        print(f"  complet +0x{node['offset']:x}: info=0x{node['node_info']:02x} "
            f"origin={node['origin']} scale={node['scale']} "
            f"hdr=[{node['header_10']:08x},{node['header_14']:08x},"
            f"{node['header_18']:08x},{node['header_1c']:08x}] "
              f"loc=0x{node['location_code']:02x} slot={node['parent_slot']} "
              f"ordinal={node['compact_ordinal']} {continuation}{leaf_page}")
        if node_bounds:
            print(f"    union {fmt_bounds(node_bounds)}")
        for child in node["children"]:
            if child["valid"]:
                print(f"    child[{child['index']:2d}] meta={child['meta']} "
                      f"q={child['q']} {fmt_bounds(child['bounds'])}")
        if name == "BLAS" and dump_page_mappings:
            page = decode_leaf_page(data, header, node)
            if page:
                mappings = map_leaf_page_children(node, page)
                ambiguous = sum(len(mapping["candidate_children"]) != 1 for mapping in mappings)
                print(f"    leaf window +0x{page['offset']:x} modes={page['modes']} "
                      f"triangles={len(mappings)} nonunique-child-candidates={ambiguous}")
                for mapping in mappings:
                    print(f"      block[{mapping['block_index']}] tri[{mapping['local_index']}] "
                          f"prim={mapping['primitive']} children={mapping['candidate_children']}")

    if name == "BLAS" and header["leaf_section"]:
        mode_histogram = Counter()
        triangle_blocks = []
        reencode_failures = []
        for index in range(header["leaf_block_count"]):
            off = header["leaf_section"] + index * TRIANGLE_BLOCK_SIZE
            mode = u32(data, off + 0x7C) >> 29
            mode_histogram[mode] += 1
            if mode == 1:
                decoded = decode_triangle_block(data, off)
                triangle_blocks.append(decoded)
                if encode_triangle_block(decoded) != data[off:off + TRIANGLE_BLOCK_SIZE]:
                    reencode_failures.append(index)
        decoded_triangles = [triangle for block in triangle_blocks for triangle in block["triangles"]]
        primitive_ids = [triangle["metadata"] & 0x7FFFFFFF for triangle in decoded_triangles]
        coverage_ok = sorted(primitive_ids) == list(range(header["primitive_count"]))
        print(f"  leaf modes={dict(sorted(mode_histogram.items()))} triangle_blocks={len(triangle_blocks)} "
              f"decoded_triangles={len(decoded_triangles)}")
        print(f"  triangle-block reencode: {'PASS' if not reencode_failures else 'FAIL ' + str(reencode_failures)}")
        print(f"  primitive-ID coverage: {'PASS' if coverage_ok else 'FAIL'}")
        block = triangle_blocks[0]
        print(f"  triangle block +0x{block['offset']:x}: mode={block['mode']} "
              f"triangles={block['triangle_count']} precision={block['precision']} "
              f"shift={block['shift']} md_anchor=0x{block['metadata_anchor']:08x}")
        print(f"    vertex bits=[96,{block['vertex_data_end']}) "
              f"metadata bits=[{block['metadata_start']},{block['vertex_topology_start']}) "
              f"topology bits=[{block['vertex_topology_start']},960)")
        for index, vertex in enumerate(block["vertices"]):
            print(f"    vertex[{index}] = ({vertex[0]:.9g}, {vertex[1]:.9g}, {vertex[2]:.9g})")
        for index, triangle in enumerate(block["triangles"]):
            print(f"    triangle[{index}] ids={triangle['vertex_ids']} alpha={triangle['alpha']} "
                  f"no_cull={triangle['force_no_cull']} md_offset={triangle['metadata_offset']} "
                  f"metadata=0x{triangle['metadata']:08x}")
    return complets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="scene directory containing AS dumps and scene.env")
    parser.add_argument("--dump-nodes", type=int, default=1, help="number of complets to print per AS")
    parser.add_argument("--dump-page-mappings", action="store_true",
                        help="correlate decoded mode-1 page triangles with child AABBs")
    args = parser.parse_args()

    env_path = args.scene / "scene.env"
    env = load_env(env_path)
    ntri = int(env["NTRI"], 0)
    tlas_base = int(env["VK_TLAS_BASE"], 0)
    blas_base = int(env["VK_BLAS_BASE"], 0)
    tlas = (args.scene / "as_TLAS.bin").read_bytes()
    blas = (args.scene / "as_BLAS.bin").read_bytes()
    ranges = [("TLAS", tlas_base, len(tlas)), ("BLAS", blas_base, len(blas))]

    print(f"scene={args.scene} NTRI={ntri} Vulkan TLAS=0x{tlas_base:x} BLAS=0x{blas_base:x}")
    tlas_nodes = print_as("TLAS", tlas, parse_header(tlas), ranges, args.dump_nodes,
                          args.dump_page_mappings)
    blas_nodes = print_as("BLAS", blas, parse_header(blas), ranges, args.dump_nodes,
                          args.dump_page_mappings)

    expected = generated_scene_bounds(ntri, env)
    actual = union_bounds(blas_nodes[0]["children"]) if blas_nodes else None
    print("\nGenerated-scene root validation:")
    print(f"  geometry {fmt_bounds(expected)}")
    if actual:
        print(f"  root     {fmt_bounds(actual)}")
        print(f"  conservative containment: {'PASS' if contains(actual, expected) else 'FAIL'}")
    else:
        print("  conservative containment: FAIL (no root bounds)")
    if not tlas_nodes:
        raise SystemExit("TLAS contains no decodable complet")


if __name__ == "__main__":
    main()
