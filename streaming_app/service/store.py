"""SQLite job status, leases and fenced audio/result writes.

Use a local disk shared by API and worker processes on one machine. Each method
opens its own connection, so instances can safely be used from thread pools.
"""

import contextlib
import hashlib
import json
import sqlite3
import time
import uuid

TERMINAL = frozenset({"succeeded", "failed", "cancelled"})


class WorkerUnavailable(Exception):
    pass


class Conflict(Exception):
    pass


class JobStore:
    def __init__(self, config):
        self.config = config
        self.root = config.data_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "jobs.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE, state TEXT NOT NULL DEFAULT 'queued',
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, deadline REAL NOT NULL,
                    attempt TEXT, lease_until REAL, chunks INTEGER NOT NULL DEFAULT 0,
                    samples INTEGER NOT NULL DEFAULT 0, total_samples INTEGER NOT NULL DEFAULT 0,
                    error TEXT, result_path TEXT, elapsed_ms REAL, rtf REAL
                );
                CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
                CREATE TABLE IF NOT EXISTS job_references (
                    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                    audio BLOB, speaker BLOB, style BLOB
                );
                CREATE TRIGGER IF NOT EXISTS release_reference AFTER UPDATE OF state ON jobs
                WHEN NEW.state IN ('succeeded','failed','cancelled')
                BEGIN
                    DELETE FROM job_references WHERE job_id=NEW.id;
                END;
                CREATE TABLE IF NOT EXISTS chunks (
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL, header TEXT NOT NULL, pcm BLOB NOT NULL,
                    PRIMARY KEY(job_id, chunk_index)
                );
                CREATE TABLE IF NOT EXISTS workers (id TEXT PRIMARY KEY, heartbeat REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS batching (
                    id INTEGER PRIMARY KEY CHECK(id=1), batches INTEGER NOT NULL,
                    job_steps INTEGER NOT NULL, max_jobs INTEGER NOT NULL,
                    multi_job_batches INTEGER NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO batching(id,batches,job_steps,max_jobs) VALUES(1,0,0,0);
            """)
        with self.connection(write=True) as db:
            if "worker_id" not in {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN worker_id TEXT")
            if "endpoint" not in {row["name"] for row in db.execute("PRAGMA table_info(workers)")}:
                db.execute("ALTER TABLE workers ADD COLUMN endpoint TEXT")
            db.execute("DROP INDEX IF EXISTS jobs_queue")
            # Legacy pending jobs have never been submitted to an engine. There
            # is no external backlog to replay after switching to direct dispatch.
            db.execute(
                "UPDATE jobs SET state='failed',error='External queue removed; resubmit this job',updated_at=? "
                "WHERE state='queued' AND attempt IS NULL",
                (time.time(),),
            )
            if "multi_job_batches" not in {row["name"] for row in db.execute("PRAGMA table_info(batching)")}:
                db.execute("ALTER TABLE batching ADD COLUMN multi_job_batches INTEGER NOT NULL DEFAULT 0")

    @contextlib.contextmanager
    def connection(self, *, write=False):
        db = sqlite3.connect(self.db, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def decode(row):
        if row is None:
            raise KeyError("Job not found")
        row = dict(row)
        row["request"] = json.loads(row["request"])
        row["request"].setdefault("streaming", True)
        return row

    def submit(self, request, idempotency_key=None):
        if idempotency_key is not None and (not idempotency_key or len(idempotency_key) > 128):
            raise ValueError("Idempotency key must contain 1–128 characters")
        # Keep clips and embeddings out of the JSON returned by every job RPC.
        request = request.copy()
        audio = request.pop("ref_audio", None)
        # Preserve fingerprints for preset jobs submitted before streaming was optional.
        if request.get("streaming") is True:
            del request["streaming"]
        encoded = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
        digest = hashlib.sha256(encoded.encode())
        if audio is not None:
            digest.update(audio)
        fingerprint = digest.hexdigest()
        now = time.time()
        with self.connection(write=True) as db:
            if idempotency_key:
                row = db.execute("SELECT * FROM jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
                if row:
                    if row["fingerprint"] != fingerprint:
                        raise Conflict("Idempotency key already used for a different request")
                    return self.decode(row)
            job_id = str(uuid.uuid4())
            attempt = str(uuid.uuid4())
            db.execute(
                """INSERT INTO jobs(id,request,fingerprint,idempotency_key,created_at,updated_at,deadline,attempt,lease_until)
                          VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    encoded,
                    fingerprint,
                    idempotency_key,
                    now,
                    now,
                    now + self.config.job_timeout,
                    attempt,
                    now + self.config.lease_seconds,
                ),
            )
            if audio is not None:
                db.execute("INSERT INTO job_references(job_id,audio) VALUES(?,?)", (job_id, audio))
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def reference_audio(self, job_id, attempt):
        with self.connection() as db:
            row = db.execute(
                "SELECT audio FROM job_references JOIN jobs ON jobs.id=job_id "
                "WHERE job_id=? AND attempt=? AND state='queued'",
                (job_id, attempt),
            ).fetchone()
            return row["audio"] if row else None

    def save_reference_vectors(self, job_id, attempt, speaker, style):
        """Replace the clip only if this attempt is still waiting for conditioning."""
        now = time.time()
        with self.connection(write=True) as db:
            return (
                db.execute(
                    "UPDATE job_references SET audio=NULL,speaker=?,style=? WHERE job_id=? "
                    "AND EXISTS (SELECT 1 FROM jobs WHERE id=job_id AND attempt=? AND state='queued' "
                    "AND deadline>? AND lease_until>?)",
                    (speaker, style, job_id, attempt, now, now),
                ).rowcount
                == 1
            )

    def get(self, job_id):
        with self.connection() as db:
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def worker_endpoint(self, job_id, attempt, *, assign=False):
        """Resolve a job's worker; assignment routes directly, without waiting for capacity."""
        now = time.time()
        with self.connection(write=assign) as db:
            job = self.decode(db.execute("SELECT * FROM jobs WHERE id=? AND attempt=?", (job_id, attempt)).fetchone())
            if job["worker_id"]:
                worker = db.execute(
                    "SELECT * FROM workers WHERE id=? AND heartbeat>? AND endpoint IS NOT NULL",
                    (job["worker_id"], now - self.config.lease_seconds),
                ).fetchone()
            elif assign:
                worker = db.execute(
                    "SELECT * FROM workers WHERE heartbeat>? AND endpoint IS NOT NULL ORDER BY random() LIMIT 1",
                    (now - self.config.lease_seconds,),
                ).fetchone()
                if worker:
                    db.execute("UPDATE jobs SET worker_id=? WHERE id=? AND attempt=?", (worker["id"], job_id, attempt))
            else:
                worker = None
            if worker is None:
                raise WorkerUnavailable("Inference worker is unavailable; retry later")
            return worker["endpoint"]

    def start(self, job_id, attempt):
        """Mark this specific attempt running when SGLang admits its prefill."""
        now = time.time()
        with self.connection(write=True) as db:
            db.execute(
                "UPDATE jobs SET state='running',updated_at=? WHERE id=? AND attempt=? "
                "AND state='queued' AND deadline>? AND lease_until>?",
                (now, job_id, attempt, now, now),
            )
            row = db.execute(
                "SELECT * FROM jobs WHERE id=? AND attempt=? AND state='running' AND deadline>? AND lease_until>?",
                (job_id, attempt, now, now),
            ).fetchone()
            if row is None:
                return None
            job = self.decode(row)
            if job["request"].get("voice") is None:
                vectors = db.execute("SELECT speaker,style FROM job_references WHERE job_id=?", (job_id,)).fetchone()
                if vectors is None or vectors["speaker"] is None or vectors["style"] is None:
                    raise ValueError("Reference audio has not been encoded")
                job["reference_vectors"] = tuple(vectors)
            return job

    def heartbeat(self, job_id, attempt):
        now = time.time()
        with self.connection(write=True) as db:
            return (
                db.execute(
                    """UPDATE jobs SET lease_until=? WHERE id=? AND attempt=?
                                 AND state IN ('queued','running') AND deadline>? AND lease_until>?""",
                    (now + self.config.lease_seconds, job_id, attempt, now, now),
                ).rowcount
                == 1
            )

    def heartbeat_attempts(self, identities):
        """Renew waiting and running attempts in one transaction."""
        now = time.time()
        with self.connection(write=True) as db:
            return {
                identity
                for identity in identities
                if db.execute(
                    "UPDATE jobs SET lease_until=? WHERE id=? AND attempt=? "
                    "AND state IN ('queued','running') AND deadline>? AND lease_until>?",
                    (now + self.config.lease_seconds, *identity, now, now),
                ).rowcount
            }

    def active(self, job_id, attempt):
        try:
            job = self.get(job_id)
        except KeyError:
            return False
        now = time.time()
        return (
            job["state"] in ("queued", "running")
            and job["attempt"] == attempt
            and job["deadline"] > now
            and job["lease_until"] > now
        )

    def append_chunk(self, job_id, attempt, header, pcm):
        now = time.time()
        with self.connection(write=True) as db:
            row = db.execute(
                """SELECT * FROM jobs WHERE id=? AND attempt=? AND state='running'
                                AND deadline>? AND lease_until>?""",
                (job_id, attempt, now, now),
            ).fetchone()
            if row is None:
                return False
            if header["index"] != row["chunks"] or len(pcm) != header["samples"] * 4:
                raise ValueError("Invalid chunk sequence or PCM length")
            db.execute(
                "INSERT INTO chunks VALUES(?,?,?,?)",
                (job_id, header["index"], json.dumps(header), pcm),
            )
            db.execute(
                """UPDATE jobs SET chunks=chunks+1,samples=samples+?,total_samples=?,updated_at=? WHERE id=?""",
                (header["samples"], header["total"], now, job_id),
            )
            return True

    def read_chunks(self, job_id, after=0, limit=8):
        with self.connection() as db:
            return [
                (json.loads(r["header"]), r["pcm"])
                for r in db.execute(
                    "SELECT * FROM chunks WHERE job_id=? AND chunk_index>=? ORDER BY chunk_index LIMIT ?",
                    (job_id, after, limit),
                )
            ]

    def chunk_snapshot(self, job_id, after=0, limit=8):
        """Read state and chunks from one consistent SQLite snapshot."""
        with self.connection() as db:
            db.execute("BEGIN")
            job = self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            chunks = [
                (json.loads(row["header"]), row["pcm"])
                for row in db.execute(
                    "SELECT header,pcm FROM chunks WHERE job_id=? AND chunk_index>=? ORDER BY chunk_index LIMIT ?",
                    (job_id, after, limit),
                )
            ]
            return job, chunks

    def active_attempts(self, identities):
        if not identities:
            return set()
        now = time.time()
        ids = [identity[0] for identity in identities]
        with self.connection() as db:
            return {
                (row["id"], row["attempt"])
                for row in db.execute(
                    f"SELECT id,attempt FROM jobs WHERE id IN ({','.join('?' for _ in ids)}) "
                    "AND state IN ('queued','running') AND deadline>? AND lease_until>?",
                    (*ids, now, now),
                )
            }

    def finish(
        self,
        job_id,
        attempt,
        *,
        error=None,
        result_path=None,
        elapsed_ms=None,
        rtf=None,
    ):
        if error is None and result_path is None:
            raise ValueError("Successful jobs require a published result")
        now = time.time()
        with self.connection(write=True) as db:
            return (
                db.execute(
                    """UPDATE jobs SET state=?,error=?,result_path=?,elapsed_ms=?,rtf=?,updated_at=?
                WHERE id=? AND attempt=? AND state IN ('queued','running') AND deadline>? AND lease_until>?
                    AND (state='running' OR ? IS NOT NULL)""",
                    (
                        "failed" if error else "succeeded",
                        error,
                        result_path,
                        elapsed_ms,
                        rtf,
                        now,
                        job_id,
                        attempt,
                        now,
                        now,
                        error,
                    ),
                ).rowcount
                == 1
            )

    def cancel(self, job_id):
        with self.connection(write=True) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError("Job not found")
            if row["state"] not in TERMINAL:
                db.execute(
                    "UPDATE jobs SET state='cancelled',updated_at=? WHERE id=?",
                    (time.time(), job_id),
                )
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def maintenance(self):
        now = time.time()
        with self.connection(write=True) as db:
            db.execute(
                """UPDATE jobs SET state='failed',error='Job deadline exceeded',updated_at=?
                          WHERE state IN ('queued','running') AND deadline<=?""",
                (now, now),
            )
            # Mark interrupted attempts failed. Automatic retries would duplicate already delivered audio.
            db.execute(
                """UPDATE jobs SET state='failed',error='Inference worker lease expired',updated_at=?
                          WHERE state IN ('queued','running') AND lease_until<=?""",
                (now, now),
            )
            expired = db.execute(
                """SELECT result_path FROM jobs WHERE state IN ('succeeded','failed','cancelled')
                                   AND updated_at<?""",
                (now - self.config.retention_seconds,),
            ).fetchall()
            db.execute(
                "DELETE FROM jobs WHERE state IN ('succeeded','failed','cancelled') AND updated_at<?",
                (now - self.config.retention_seconds,),
            )
            db.execute(
                "DELETE FROM workers WHERE heartbeat<?",
                (now - self.config.lease_seconds,),
            )
        for row in expired:
            if row["result_path"]:
                (self.root / row["result_path"]).unlink(missing_ok=True)
        # Recover files left between WAV publication and its database commit by
        # a process crash. Protect every result still referenced by a retained job.
        with self.connection() as db:
            referenced = {row[0] for row in db.execute("SELECT result_path FROM jobs WHERE result_path IS NOT NULL")}
            for row in db.execute("SELECT id,attempt FROM jobs WHERE state IN ('queued','running')"):
                stem = f"results/{row['id']}-{row['attempt']}"
                referenced.update({stem + ".tmp", stem + ".wav"})
        results = self.root / "results"
        if results.exists():
            for path in results.iterdir():
                try:
                    if (
                        path.is_file()
                        and path.stat().st_mtime < now - self.config.retention_seconds
                        and str(path.relative_to(self.root)) not in referenced
                    ):
                        path.unlink(missing_ok=True)
                except FileNotFoundError:
                    # API and worker janitors may remove the same expired file.
                    continue

    def worker_heartbeat(self, worker_id, endpoint=None):
        with self.connection(write=True) as db:
            db.execute(
                "INSERT INTO workers(id,heartbeat,endpoint) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET heartbeat=excluded.heartbeat,endpoint=coalesce(excluded.endpoint,endpoint)",
                (worker_id, time.time(), endpoint),
            )

    def health(self):
        with self.connection() as db:
            counts = {r[0]: r[1] for r in db.execute("SELECT state,count(*) FROM jobs GROUP BY state")}
            ready = (
                db.execute(
                    "SELECT count(*) FROM workers WHERE heartbeat>? AND endpoint IS NOT NULL",
                    (time.time() - self.config.lease_seconds,),
                ).fetchone()[0]
                > 0
            )
            batching = dict(
                db.execute("SELECT batches,job_steps,max_jobs,multi_job_batches FROM batching WHERE id=1").fetchone()
            )
        return {"ready": ready, "jobs": counts, "batching": batching}

    def record_batch(self, size):
        self.record_batches(1, size, size, int(size > 1))

    def record_batches(self, batches, job_steps, max_jobs, multi_job_batches):
        with self.connection(write=True) as db:
            db.execute(
                """UPDATE batching SET batches=batches+?,job_steps=job_steps+?,max_jobs=max(max_jobs,?),
                          multi_job_batches=multi_job_batches+? WHERE id=1""",
                (batches, job_steps, max_jobs, multi_job_batches),
            )
