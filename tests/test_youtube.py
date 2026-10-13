"""tailor.youtube: no network. Annotation parsing, selection order, crop geometry, paths, index, manifest."""

from __future__ import annotations

import pandas as pd
import pytest
from tailor import youtube as Y

SAMPLE = """Identity  : \tid10277
Reference : \ttbh20gz_KRA
Offset    : \t4
FV Conf   : \t17.580
ASD Conf  : \t5.536

FRAME \tX \tY \tW \tH
008470 \t156 \t95 \t187 \t186
008471 \t156 \t95 \t187 \t186
008472 \t135 \t95 \t187 \t186
008473 \t135 \t95 \t187 \t186
008474 \t115 \t100 \t180 \t180
"""


def test_parse_vox1_txt():
    u = Y.parse_vox1_txt(SAMPLE, "00022")
    assert (u.speaker, u.ytid, u.utt, u.uid) == ("id10277", "tbh20gz_KRA", "00022", "id10277/tbh20gz_KRA/00022")
    assert len(u.frames) == 5 and u.frames[0] == (8470, 156, 95, 187, 186)
    s, e = u.span
    assert s == pytest.approx(8470 / 25) and e == pytest.approx(8475 / 25)
    t, box = u.middle()  # frame index 2 of 5
    assert t == pytest.approx(8472.5 / 25) and box == (135, 95, 187, 186)


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        Y.parse_vox1_txt("nothing here", "1")


def _u(spk, vid, n):
    return Y.Vox1Utt(spk, vid, f"{n:05d}", [(n * 100, 1, 1, 10, 10)])


def test_select_vox1_round_robin_speakers_then_videos():
    utts = [_u("a", "v1", 1), _u("a", "v1", 2), _u("a", "v2", 3), _u("b", "w1", 4), _u("b", "w1", 5), _u("c", "x1", 6)]
    order = Y.select_vox1(utts, None)
    assert [u.speaker for u in order[:3]] == ["a", "b", "c"]  # one per speaker first
    assert order[3].speaker == "a" and order[3].ytid == "v2"  # then a new video of speaker a
    assert len(order) == 6 and len({u.uid for u in order}) == 6
    assert len(Y.select_vox1(utts, 2)) == 2


def test_round_robin_prefix_balanced():
    out = Y.round_robin({"x": [1, 2, 3], "y": [4], "z": [5, 6]})
    assert out == [1, 4, 5, 2, 6, 3]


def test_square_crop_box_inside_and_loose():
    x0, y0, x1, y1 = Y.square_crop_box((100, 100, 90, 80), 640, 360)
    assert x1 - x0 == y1 - y0 == 180  # 2.0 x max(w, h)
    assert x0 <= 145 <= x1 and y0 <= 140 <= y1
    # near an edge: window shifted, not shrunk
    x0, y0, x1, y1 = Y.square_crop_box((0, 0, 90, 90), 640, 360)
    assert (x0, y0) == (0, 0) and x1 - x0 == 180
    # bigger than the image: clipped to the short side
    x0, y0, x1, y1 = Y.square_crop_box((10, 10, 300, 300), 640, 360)
    assert y1 - y0 == 360 and 0 <= x0 and x1 <= 640


def test_scale_box_reference_height():
    box, s = Y.scale_box((100, 50, 90, 90), 720)
    assert s == 2.0 and box == (200, 100, 180, 180)
    box, s = Y.scale_box((100, 50, 90, 90), 360)
    assert s == 1.0


def _vb(lang, spk, vid, start):
    return Y.Vb2Utt(spk, lang, vid, float(start), float(start) + 4)


def test_select_diverse_languages_then_speakers_and_caps():
    c = []
    for i in range(30):
        c.append(_vb("English", f"e{i % 10}", f"ev{i}", i))
    for i in range(6):
        c.append(_vb("German", f"g{i % 2}", f"gv{i}", i))
    for i in range(4):
        c.append(_vb("Bengali", "b0", f"bv{i}", i))
        c.append(_vb("bn", "b1", f"bw{i}", i))
    order = Y.select_diverse(c, n_english=12, per_turn=2, seed=0)
    assert not any(u.language.lower() in Y.BANNED_LANGS for u in order)
    assert sum(u.language == "English" for u in order) == 12
    assert sum(u.language == "German" for u in order) == 6  # non-English unbounded
    assert len({u.uid for u in order}) == len(order)
    head = order[:8]  # early prefix already mixes both languages
    assert {u.language for u in head} == {"English", "German"}
    # per visit at most 2 utterances of a speaker
    assert order[0].speaker != order[2].speaker or order[0].language != order[2].language
    lim = Y.select_diverse(c, n_english=12, limit=5)
    assert len(lim) == 5


def test_select_diverse_prefers_distinct_videos_per_speaker():
    c = [_vb("French", "s", "v1", 0), _vb("French", "s", "v1", 10), _vb("French", "s", "v2", 0), _vb("French", "s", "v2", 9)]
    first_visit = Y.select_diverse(c, per_turn=2)[:2]
    assert {u.ytid for u in first_visit} == {"v1", "v2"}


def test_paths_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("TAILOR_DATA", str(tmp_path))
    u = Y.Vox1Utt("id1", "vid", "00003", [(1, 0, 0, 1, 1)])
    assert Y.vox1_face_path(u) == tmp_path / "raw/youtube/vox1test/id1/vid/00003.jpg"
    assert Y.vox1_voice_path(u) == tmp_path / "raw/youtube/vox1test/id1/vid/00003.wav"
    assert Y.vb2_stem("German", "id9", "abc", 12.5) == tmp_path / "raw/youtube/voxblink2/German/id9/abc_12.5"


def test_classify_error_and_stop():
    assert Y.classify_error("ERROR: [youtube] x: Video unavailable") == "unavailable"
    assert Y.classify_error("ERROR: Private video. Sign in") == "private"
    assert Y.classify_error("HTTP Error 429: Too Many Requests") == "rate_limited"
    with pytest.raises(Y.StopRun):
        Y.classify_error("Sign in to confirm you're not a bot")


def test_index_resume_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("TAILOR_DATA", str(tmp_path))
    idx = Y.Index("voxblink2")
    face = tmp_path / "f.jpg"
    voice = tmp_path / "v.wav"
    face.write_bytes(b"x")
    voice.write_bytes(b"y")
    ok = _vb("German", "id1", "vid1", 3)
    gone = _vb("German", "id1", "vid2", 3)
    flaky = _vb("German", "id1", "vid3", 3)
    idx.add(Y._vb2_row(ok, "ok", face=str(face), voice=str(voice)))
    idx.add(Y._vb2_row(gone, "fail", "unavailable"))
    idx.add(Y._vb2_row(flaky, "fail", "error"))
    idx2 = Y.Index("voxblink2")  # reload from disk
    assert idx2.done(ok.uid) and idx2.done(gone.uid) and not idx2.done(flaky.uid)
    for _ in range(Y.MAX_ATTEMPTS):
        idx2.add(Y._vb2_row(flaky, "fail", "error"))
    assert idx2.done(flaky.uid)  # never retried forever
    df = idx2.to_parquet()
    assert list(df.columns)[:9] == ["utt_id", "speaker", "language", "ytid", "start", "end", "face_path",
                                    "voice_path", "status"]
    m = Y.manifest("voxblink2")
    assert sorted(m.modality) == ["face", "voice"]
    assert set(m.loader) == {"file"} and m.external.all() and (m.identity == "voxblink2_id1").all()
    assert (m.lang_folder == "German").all() and (m.video == "vid1").all()
    assert m.uid.is_unique
    assert isinstance(m, pd.DataFrame)


def test_write_wav_roundtrip(tmp_path):
    import numpy as np
    import soundfile as sf

    y = (np.sin(np.arange(16000) / 10) * 0.5).astype("float32")
    Y.write_wav(tmp_path / "a" / "b.wav", y)
    z, sr = sf.read(tmp_path / "a" / "b.wav", dtype="float32")
    assert sr == 16000 and len(z) == 16000 and np.abs(z - y).max() < 1e-3


VB2_TXT = ("Identity:\tid014705\nReference:\ta2f3IsxTkWw\nStart and Duration:\t4.340\t2.770\nKBPS:\t470.179\n\n"
           "FRAME\tX\tY\tW\tH\n\n" + "".join(f"{n:06d}\t440\t52\t239\t338\n" for n in range(108, 178)))


def test_parse_vb2_meta():
    st, en, box = Y.parse_vb2_meta(VB2_TXT)  # real format: 7 header lines, frames at 25 fps, official cropper
    assert st == pytest.approx(108 / 25) and en == pytest.approx(177 / 25) and box == (440, 52, 239, 338)


def test_vb2_face_crop_and_fallback():
    from PIL import Image

    im = Image.new("RGB", (640, 360))
    out, note = Y.vb2_face(im, (100, 100, 50, 60), ref_h=360)
    assert out.size == (224, 224) and note == ""
    out, note = Y.vb2_face(im, (600, 300, 100, 100), ref_h=360)  # box outside the frame
    assert out.size == (224 * 640 // 360, 224) and note == "full_frame"
    # box annotated on a 720-high stream, fetched at 360: scaled by 0.5, fits
    out, note = Y.vb2_face(im, (400, 200, 200, 200), ref_h=720)
    assert out.size == (224, 224) and note == ""


def test_build_candidates_from_synthetic_tars(tmp_path):
    import io
    import tarfile

    def add(tf, name, text):
        b = text.encode()
        ti = tarfile.TarInfo(name)
        ti.size = len(b)
        tf.addfile(ti, io.BytesIO(b))

    asr = ["id1-abc-00000\tde\tx\t[]", "id1-abc-00001\tde\ty\t[]", "id2-def-00000\tbn\tz\t[]",
           "id3-ghi-00000\ten\tz\t[]", "id3-ghi-00001\ten\tz\t[]"]
    with tarfile.open(tmp_path / "asr_res.tar.gz", "w:gz") as tf:
        add(tf, "asr_res/a", "\n".join(asr))
    with tarfile.open(tmp_path / "vb2_meta.tar.gz", "w:gz") as tf:
        for spk, vid in [("id1", "abc"), ("id2", "def"), ("id3", "ghi")]:
            for u in ("00000", "00001"):
                add(tf, f"meta/{spk}/{vid}/{u}.txt", VB2_TXT)
    Y.build_candidates(tmp_path)
    df = pd.read_parquet(tmp_path / "vb2_candidates.parquet")
    assert set(df.speaker) == {"id1"}  # Bengali and English speakers dropped (no English from VoxBlink2)
    assert set(df[df.speaker == "id1"].language) == {"de"} and len(df) == 2
    c = Y.load_vb2_candidates(tmp_path)
    assert c[0].box == (440, 52, 239, 338)


def test_age_gate_is_a_per_video_failure_not_a_stop():
    from tailor.youtube import classify_error

    assert classify_error("ERROR: [youtube] x: Sign in to confirm your age. This video may be inappropriate") == "age"
    assert classify_error("ERROR: [youtube] x: Private video. Sign in if you've been granted access") == "private"
    assert classify_error("ERROR: HTTP Error 403: Forbidden") == "forbidden"


def test_bot_check_stops_the_run():
    import pytest

    from tailor.youtube import StopRun, classify_error

    with pytest.raises(StopRun):
        classify_error("ERROR: [youtube] x: Sign in to confirm you're not a bot")
    assert classify_error("ERROR: [youtube] x: Please sign in. Use --cookies-from-browser") == "login_required"


def test_network_errors_are_retryable_and_never_count_as_attempts(tmp_path, monkeypatch):
    from tailor import youtube

    msg = "ERROR: [youtube] x: Unable to download API page: HTTPSConnection(host='www.youtube.com'): Failed to resolve"
    assert youtube.classify_error(msg) == "network"
    monkeypatch.setattr(youtube, "root", lambda ds: tmp_path)
    idx = youtube.Index("voxblink2")
    for _ in range(5):
        idx.add({"utt_id": "u1", "status": "fail", "reason": "error", "note": msg})
    assert not idx.done("u1")  # legacy network rows (reason 'error') never exhaust the attempts


def test_not_available_is_permanent_unavailable():
    from tailor.youtube import classify_error

    assert classify_error("ERROR: [youtube] x: This video is not available") == "unavailable"
