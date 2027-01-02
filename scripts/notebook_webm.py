"""Pack Pillow-encoded VP8 keyframes into a seekable, video-only WebM."""

from io import BytesIO
from struct import pack


# https://www.webmproject.org/docs/container/
# Each accepted state has one independent keyframe and one cue point.
FRAME_MILLISECONDS = 1000


def element(identifier, payload):
    if isinstance(payload, int):
        payload = payload.to_bytes(max(1, (payload.bit_length() + 7) // 8), "big")
    elif isinstance(payload, str):
        payload = payload.encode("ascii")
    size = len(payload)
    width = next(n for n in range(1, 9) if size < (1 << (7 * n)) - 1)
    return bytes.fromhex(identifier) + (size | (1 << (7 * width))).to_bytes(width, "big") + payload


def vp8(image):
    with BytesIO() as stream:
        image.convert("RGB").save(stream, format="WEBP", lossless=False, quality=80)
        webp = stream.getvalue()
    if webp[:4] != b"RIFF" or webp[8:16] != b"WEBPVP8 ":
        raise ValueError("the notebook renderer expected a simple VP8 WebP frame")
    length = int.from_bytes(webp[16:20], "little")
    return webp[20:20 + length]


def video(images):
    width, height = images[0].size
    frame_time = FRAME_MILLISECONDS
    ebml = element("1a45dfa3", b"".join([
        element("4286", 1), element("42f7", 1), element("42f2", 4), element("42f3", 8),
        element("4282", "webm"), element("4287", 2), element("4285", 2),
    ]))
    info = element("1549a966", b"".join([
        element("2ad7b1", 1_000_000),  # Millisecond timestamps.
        element("4489", pack(">d", len(images) * frame_time)),
        element("4d80", "py-dealii"), element("5741", "py-dealii"),
    ]))
    track = element("1654ae6b", element("ae", b"".join([
        element("d7", 1), element("73c5", 1), element("83", 1), element("9c", 0),
        element("86", "V_VP8"), element("23e383", frame_time * 1_000_000),
        element("e0", element("b0", width) + element("ba", height)),
    ])))

    def seek_cues(position):
        return element("114d9b74", element("4dbb", element("53ab", bytes.fromhex("1c53bb6b"))
                       + element("53ac", position.to_bytes(8, "big"))))

    offset = len(seek_cues(0)) + len(info) + len(track)
    clusters, cues = [], []
    for index, image in enumerate(images):
        if image.size != (width, height):
            raise ValueError("video frames must have the same resolution")
        timestamp = index * frame_time
        # Track 1, cluster-relative timestamp 0, and a keyframe flag.
        cluster = element("1f43b675", element("e7", timestamp)
                          + element("a3", b"\x81\x00\x00\x80" + vp8(image)))
        cues.append(element("bb", element("b3", timestamp)
                            + element("b7", element("f7", 1) + element("f1", offset))))
        clusters.append(cluster)
        offset += len(cluster)
    segment = seek_cues(offset) + info + track + b"".join(clusters) + element("1c53bb6b", b"".join(cues))
    return ebml + element("18538067", segment)
