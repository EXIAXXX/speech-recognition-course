from vqanon.demo_server import parse_multipart


def test_parse_multipart_extracts_upload_and_parameters():
    body = (
        b"--demo-boundary\r\n"
        b'Content-Disposition: form-data; name="audio"; filename="speech.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\nWAVE-DATA\r\n"
        b"--demo-boundary\r\n"
        b'Content-Disposition: form-data; name="f0_strategy"\r\n\r\nrandom\r\n'
        b"--demo-boundary--\r\n"
    )

    fields = parse_multipart("multipart/form-data; boundary=demo-boundary", body)

    assert fields["audio"] == ("speech.wav", b"WAVE-DATA")
    assert fields["f0_strategy"] == ("", b"random")
