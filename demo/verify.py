"""Exercise the production website receiver on the saved demo, entirely offline."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, TemporaryFile

from web_deploy import snapshot_sync as sync

WEBSITE = Path(__file__).resolve().with_name("website")


def transfer(source, mirror):
    with TemporaryFile() as stream:
        sync.write_tar(source, stream)
        stream.seek(0)
        return sync.receive(stream, mirror)


def check():
    manifest = sync.raw_json(WEBSITE / sync.MANIFEST)
    inventory = sync.validate_inventory(manifest)
    if manifest.get("offline_demo") is not True:
        raise ValueError("Expected the offline demo manifest")
    for name in inventory:
        path = WEBSITE / name
        if not path.resolve(strict=True).is_relative_to(WEBSITE) or path.is_symlink():
            raise ValueError(f"Unsafe demo input {name}")

    with TemporaryDirectory(prefix="radar-demo-") as temp:
        mirror = Path(temp) / "mirror"
        receipt = transfer(WEBSITE, mirror)
        current = mirror / "current"
        accepted = current.resolve(strict=True)
        source = receipt["source"]
        print(f"PASS  Verified {receipt['files']} files, {source['tool_count']} tools, "
              f"forecast run {source['radar_run_id']}")

        # Change one byte in a separate copy, leaving its checksum unchanged.
        damaged = shutil.copytree(accepted, Path(temp) / "damaged")
        health = damaged / "health.json"
        data = bytearray(health.read_bytes())
        data[0] ^= 1
        health.write_bytes(data)
        try:
            transfer(damaged, mirror)
        except sync.MirrorError as error:
            if str(error) != "Mirror member checksum mismatch":
                raise
        else:
            raise AssertionError("Receiver accepted damaged data")

        status = sync.raw_json(mirror / "sync_status.json")
        if (status["status"] != "failed" or not status["last_good_retained"]
                or current.resolve(strict=True) != accepted
                or sync.validate_release(current) != source):
            raise AssertionError("Failed transfer did not preserve the verified release")
        print("PASS  Rejected damaged copy and retained the verified release")


if __name__ == "__main__":
    check()
