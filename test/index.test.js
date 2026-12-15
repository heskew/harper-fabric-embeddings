/**
 * Basic tests for harper-fabric-embeddings.
 *
 * Run with a model file:
 *   MODEL_PATH=/path/to/model.gguf npm test
 *
 * Without MODEL_PATH, only unit tests (error handling, binary discovery) run.
 */

import { describe, it, before, after, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash, Hash } from 'node:crypto';
import { mkdtempSync, readdirSync, readFileSync, unlinkSync, utimesSync, writeFileSync } from 'node:fs';
import fsPromises, { rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { _models } from '../dist/engine.js';
import {
	init,
	embed,
	embedBatch,
	dimensions,
	dispose,
	downloadModel,
	handleApplication,
	register,
	EmbeddingEngine,
	decodeAndEmbed,
	renderTemplate,
	resolveEngineTemplates,
	validateTemplates,
	readGgufPooling,
	assertDeclaredPooling,
} from '../dist/index.js';

// ─── Unit tests (no model needed) ──────────────────────────────────────────

describe('findAddonBinary', () => {
	it('finds a platform binary if installed', async () => {
		// This will throw if no binary is found — that's fine for CI
		// where @node-llama-cpp/* may not be installed
		try {
			await init({ modelPath: '/nonexistent.gguf' });
		} catch (err) {
			// Expected: either "Model file not found" (binary found, model missing)
			// or "No llama-addon.node binary found" (no platform package)
			assert.ok(
				err.message.includes('Model file not found') || err.message.includes('No llama-addon.node binary found'),
				`Unexpected error: ${err.message}`
			);
		} finally {
			await dispose();
		}
	});
});

describe('error handling', () => {
	it('throws when not initialized', async () => {
		await assert.rejects(() => embed('hello'), /Not initialized/);
	});

	it('throws for missing modelPath', async () => {
		await assert.rejects(() => init({}), /Either modelPath or modelsDir is required/);
	});

	it('throws for nonexistent model file', async () => {
		await assert.rejects(() => init({ modelPath: '/nonexistent.gguf' }), /Model file not found/);
	});

	it('embedBatch throws when not initialized', async () => {
		await assert.rejects(() => embedBatch(['hello']), /Not initialized/);
	});
});

describe('downloadModel', () => {
	it('pins the shipped model revisions, sizes and SHA-256 digests', () => {
		const v1 = _models['nomic-embed-text'];
		assert.equal(v1.revision, '0188c9bf409793f810680a5a431e7b899c46104c');
		assert.equal(v1.size, 84106624);
		assert.equal(v1.sha256, 'd4e388894e09cf3816e8b0896d81d265b55e7a9fff9ab03fe8bf4ef5e11295ac');
		const v2 = _models['nomic-embed-text-v2-moe'];
		assert.equal(v2.revision, 'ffbcf4c99e5d617dda10ec8c0e9f75754b0cbb80');
		assert.equal(v2.size, 344120288);
		assert.equal(v2.sha256, 'b5fb2811647b8ef461519a68a3bf67014a84a66a130c8a2af9413ff9f06d3f22');
	});

	it('throws for unknown model name', async () => {
		await assert.rejects(() => downloadModel('/tmp', 'nonexistent-model'), /Unknown model/);
	});

	it('returns existing path if file already downloaded', async () => {
		const dir = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		try {
			// Create a fake model file matching the registry filename
			const fakeModel = join(dir, 'nomic-embed-text-v1.5.Q4_K_M.gguf');
			writeFileSync(fakeModel, 'fake');

			const result = await downloadModel(dir, 'nomic-embed-text');
			assert.equal(result, fakeModel);
		} finally {
			await rm(dir, { recursive: true });
		}
	});

	it('waits for another worker to publish while the lock is fresh', async () => {
		const dir = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		try {
			// Create the .downloading lock file to simulate another worker downloading
			const lockFile = join(dir, 'nomic-embed-text-v1.5.Q4_K_M.gguf.downloading');
			writeFileSync(lockFile, '');

			// Simulate the other worker finishing by creating the final file after a delay
			const destFile = join(dir, 'nomic-embed-text-v1.5.Q4_K_M.gguf');
			setTimeout(() => writeFileSync(destFile, 'fake'), 600);

			const result = await downloadModel(dir, 'nomic-embed-text');
			assert.equal(result, destFile);
		} finally {
			await rm(dir, { recursive: true });
		}
	});
});

describe('handleApplication', () => {
	it('is async and returns a promise', () => {
		assert.equal(typeof handleApplication, 'function');
		// Verify it returns a promise (will reject since no model, but it's a promise)
		const scope = {
			directory: '/nonexistent',
			options: Object.assign({}, { on() {} }),
			on() {},
		};
		const result = handleApplication(scope);
		assert.ok(result instanceof Promise);
		// Let it reject gracefully
		result.catch(() => {});
	});

	it('reads options via getAll() when available (Harper OptionsWatcher interface)', async () => {
		// Harper's scope.options is an OptionsWatcher — config values live behind
		// .getAll() / .get([key]), not direct property access. Assert the module
		// calls getAll() to read config so it actually honors config.yaml overrides.
		let getAllCalls = 0;
		const scope = {
			directory: '/nonexistent-dir-that-wont-exist',
			options: {
				getAll() {
					getAllCalls++;
					return { modelName: 'nomic-embed-text-v2-moe', modelsDir: '/nonexistent-models-dir' };
				},
				on() {},
			},
			on() {},
		};
		await handleApplication(scope).catch(() => {
			// Expected to reject — we don't care about the error, only that getAll()
			// was consulted before the failure.
		});
		assert.ok(getAllCalls > 0, 'Expected getAll() to be called at least once when reading config');
	});
});

// ─── Harper models-backend factory (unit) ──────────────────────────────────

describe('register (Harper models backend factory)', () => {
	const originalModels = globalThis.models;

	function fakeModels() {
		const calls = { registered: [] };
		globalThis.models = {
			defineBackend(spec) {
				calls.spec = spec;
				return { __defined: spec };
			},
			registerBackend(kind, id, backend) {
				calls.registered.push({ kind, id, backend });
			},
		};
		return calls;
	}

	afterEach(() => {
		if (originalModels === undefined) delete globalThis.models;
		else globalThis.models = originalModels;
	});

	it('rejects a non-embedding kind', async () => {
		fakeModels();
		await assert.rejects(
			() => register({ logicalName: 'gen', kind: 'generative', config: { modelPath: '/nonexistent.gguf' } }),
			/embedding backend/
		);
	});

	it('rejects when the models global is unavailable', async () => {
		delete globalThis.models;
		await assert.rejects(
			() => register({ logicalName: 'default', kind: 'embedding', config: { modelPath: '/nonexistent.gguf' } }),
			/models.*not available/
		);
	});

	it('rejects at registration when modelPath/modelsDir are missing', async () => {
		fakeModels();
		await assert.rejects(
			() => register({ logicalName: 'default', kind: 'embedding', config: {} }),
			/Either modelPath or modelsDir is required/
		);
	});

	it('rejects at registration on an unknown model name (via the `model` alias)', async () => {
		fakeModels();
		await assert.rejects(
			() =>
				register({ logicalName: 'default', kind: 'embedding', config: { modelsDir: '/tmp', model: 'not-a-model' } }),
			/Unknown model: not-a-model/
		);
	});

	it('registers under the logical name without awaiting model load (fast boot)', async () => {
		const calls = fakeModels();
		await register({ logicalName: 'local', kind: 'embedding', config: { modelPath: '/nonexistent.gguf' } });
		assert.equal(calls.registered.length, 1);
		assert.equal(calls.registered[0].kind, 'embedding');
		assert.equal(calls.registered[0].id, 'local');
		assert.equal(calls.spec.name, 'fabric-embeddings:nonexistent.gguf');
		assert.equal(typeof calls.spec.embed, 'function');
	});

	it('first embed call surfaces the init failure, and later calls retry', async () => {
		const calls = fakeModels();
		await register({ logicalName: 'local', kind: 'embedding', config: { modelPath: '/nonexistent.gguf' } });
		await assert.rejects(() => calls.spec.embed('hello', {}), /Model file not found/);
		// A failed attempt resets — the next call retries (and fails the same way here).
		await assert.rejects(() => calls.spec.embed(['a', 'b'], {}), /Model file not found/);
	});

	it('supports multiple registrations with independent engines', async () => {
		const calls = fakeModels();
		await register({ logicalName: 'one', kind: 'embedding', config: { modelPath: '/one.gguf' } });
		await register({ logicalName: 'two', kind: 'embedding', config: { modelPath: '/two.gguf' } });
		assert.deepEqual(
			calls.registered.map((r) => r.id),
			['one', 'two']
		);
	});

	it('coerces string numeric config values (YAML env-var expansion)', async () => {
		const calls = fakeModels();
		await register({
			logicalName: 'coerced',
			kind: 'embedding',
			config: { modelPath: '/nonexistent.gguf', threads: '4', contextSize: '2048', batchSize: '1024', gpuLayers: '0' },
		});
		assert.equal(calls.registered.length, 1);
	});

	it('rejects a non-numeric config value at registration', async () => {
		fakeModels();
		await assert.rejects(
			() => register({ logicalName: 'bad', kind: 'embedding', config: { modelPath: '/x.gguf', threads: 'lots' } }),
			/threads must be a finite number/
		);
	});

	it('rejects a batchSize too small for BOS + token + EOS', async () => {
		fakeModels();
		await assert.rejects(
			() => register({ logicalName: 'tiny', kind: 'embedding', config: { modelPath: '/x.gguf', batchSize: 2 } }),
			/batchSize must be at least 3/
		);
	});
});

// ─── Prompt templates (#4) ──────────────────────────────────────────────────

describe('renderTemplate', () => {
	it('interpolates {text} and extra placeholders', () => {
		assert.equal(
			renderTemplate('Instruct: {task}\nQuery: {text}', { task: 'find docs', text: 'hello' }),
			'Instruct: find docs\nQuery: hello'
		);
	});

	it('renders {{ and }} as literal braces', () => {
		assert.equal(renderTemplate('{{json}} {text}', { text: 'x' }), '{json} x');
	});

	it('is single-pass: placeholder values are not re-expanded', () => {
		assert.equal(
			renderTemplate('{task} | {text}', { task: 'literal {text} inside', text: 'x' }),
			'literal {text} inside | x'
		);
	});

	it('throws on a placeholder with no value', () => {
		assert.throws(
			() => renderTemplate('Instruct: {task}\nQuery: {text}', { text: 'x' }),
			/No value for template placeholder \{task\}/
		);
	});

	it('never resolves prototype properties as placeholder values', () => {
		assert.throws(() => renderTemplate('{toString} {text}', { text: 'x' }), /No value for template placeholder/);
	});

	it('renders the built-in nomic templates byte-identically to the legacy prefixes', () => {
		// Downstream HNSW corpora are stamped against the exact old strings —
		// one character of drift (trailing space, added newline) silently
		// invalidates every stored vector.
		assert.equal(renderTemplate('search_document: {text}', { text: 'hello world' }), 'search_document: hello world');
		assert.equal(renderTemplate('search_query: {text}', { text: 'hello world' }), 'search_query: hello world');
		assert.equal(renderTemplate('search_document: {text}', { text: '' }), 'search_document: ');
	});

	it('inserts replacement-pattern tokens in values literally (function replacer)', () => {
		assert.equal(renderTemplate('search_document: {text}', { text: "$& $1 $' $$" }), "search_document: $& $1 $' $$");
	});
});

describe('resolveEngineTemplates', () => {
	it('modelName-only construction (the models-backend production path) resolves registry templates', () => {
		const templates = resolveEngineTemplates({ modelsDir: '/x', modelName: 'nomic-embed-text' });
		assert.equal(templates.document, 'search_document: {text}');
		assert.equal(templates.query, 'search_query: {text}');
	});

	it('defaults to the nomic-embed-text entry when modelName is omitted', () => {
		const templates = resolveEngineTemplates({ modelsDir: '/x' });
		assert.equal(templates.document, 'search_document: {text}');
	});

	it('explicit modelPath without templates resolves none (legacy-fallback territory)', () => {
		assert.equal(resolveEngineTemplates({ modelPath: '/m.gguf' }), undefined);
	});

	it('explicit templates win over the registry entry', () => {
		const templates = resolveEngineTemplates({
			modelsDir: '/x',
			modelName: 'nomic-embed-text',
			templates: { document: 'D {text}' },
		});
		assert.equal(templates.document, 'D {text}');
	});
});

describe('validateTemplates', () => {
	it('accepts a Qwen3-style template block', () => {
		validateTemplates({
			document: '{text}',
			query: 'Instruct: {task}\nQuery: {text}',
			defaults: { task: 'Given a search query, retrieve relevant passages' },
		});
	});

	it('rejects an unknown placeholder with no default', () => {
		assert.throws(() => validateTemplates({ document: '{title} | {text}' }), /\{title\}.*neither/);
	});

	it('rejects unescaped braces (placeholder typos)', () => {
		assert.throws(() => validateTemplates({ document: 'search { text }' }), /unescaped/);
	});

	it("rejects defaults that define 'text'", () => {
		assert.throws(() => validateTemplates({ document: '{text}', defaults: { text: 'nope' } }), /may not define 'text'/);
	});

	it('rejects a non-string template side', () => {
		assert.throws(() => validateTemplates({ document: 42 }), /must be a string/);
	});

	it('rejects a template that omits {text} (static-prompt typo)', () => {
		assert.throws(
			() => validateTemplates({ query: 'Instruct: {task}', defaults: { task: 'retrieve' } }),
			/must include the \{text\} placeholder/
		);
	});

	it('rejects prototype-property placeholder names (no `in`-chain leak)', () => {
		assert.throws(() => validateTemplates({ query: '{toString} {text}' }), /\{toString\}/);
	});

	it('rejects unrecognized top-level keys (a typo like documnet would silently unprefix embeds)', () => {
		assert.throws(
			() => validateTemplates({ documnet: 'search_document: {text}', query: 'search_query: {text}' }),
			/unrecognized key 'documnet'/
		);
	});
});

describe('templates at registration', () => {
	const originalModels = globalThis.models;

	afterEach(() => {
		if (originalModels === undefined) delete globalThis.models;
		else globalThis.models = originalModels;
	});

	function fakeModels() {
		globalThis.models = {
			defineBackend(spec) {
				return spec;
			},
			registerBackend() {},
		};
	}

	it('accepts a valid templates block in backend config', async () => {
		fakeModels();
		await register({
			logicalName: 'templated',
			kind: 'embedding',
			config: {
				modelPath: '/nonexistent.gguf',
				templates: { query: 'Instruct: {task}\nQuery: {text}', defaults: { task: 'retrieve' } },
			},
		});
	});

	it('rejects an invalid templates block at registration, not first embed', async () => {
		fakeModels();
		await assert.rejects(
			() =>
				register({
					logicalName: 'bad',
					kind: 'embedding',
					config: { modelPath: '/nonexistent.gguf', templates: { document: '{unknown} {text}' } },
				}),
			/\{unknown\}/
		);
	});
});

describe('EmbeddingEngine dispose', () => {
	it('embedMany after dispose fails fast without touching native resources', async () => {
		const engine = new EmbeddingEngine({ modelPath: '/nonexistent.gguf' });
		await engine.dispose();
		await assert.rejects(() => engine.embedMany(['hello']), /disposed/);
	});
});

// ─── decodeAndEmbed / KV-cache clearing between decodes (issue #8) ─────────

describe('decodeAndEmbed', () => {
	// Fake LlamaContext double matching the shape engine.ts declares for the
	// native AddonContext binding (initBatch/addToBatch/decodeBatch/
	// getEmbedding/disposeSequence). Records call order so tests can assert
	// the KV-cache eviction actually happens before EACH decode, not just
	// that decoding still "works" on a happy path.
	function fakeContext() {
		const calls = [];
		return {
			calls,
			disposeSequence(seq) {
				calls.push({ op: 'disposeSequence', seq });
			},
			initBatch(size) {
				calls.push({ op: 'initBatch', size });
			},
			addToBatch(seq, pos, tokens) {
				calls.push({ op: 'addToBatch', seq, pos, tokenCount: tokens.length });
			},
			async decodeBatch() {
				calls.push({ op: 'decodeBatch' });
			},
			getEmbedding(tokenCount) {
				calls.push({ op: 'getEmbedding', tokenCount });
				return Float64Array.from({ length: 4 }, (_, i) => i + 1);
			},
		};
	}

	it('clears the KV cache (disposeSequence(0)) before every decode, including the second one on the same context', async () => {
		const ctx = fakeContext();
		await decodeAndEmbed(ctx, Uint32Array.from([1, 2, 3]));
		await decodeAndEmbed(ctx, Uint32Array.from([4, 5]));

		const disposeCalls = ctx.calls.filter((c) => c.op === 'disposeSequence');
		assert.equal(disposeCalls.length, 2, 'expected disposeSequence(0) once per decode, not just once up front');
		assert.deepEqual(
			disposeCalls.map((c) => c.seq),
			[0, 0]
		);

		// A clear that only ran before the FIRST call would still leave the
		// second decode's stale cache in place — the exact bug in #8. Assert the
		// second disposeSequence lands strictly between the two addToBatch calls.
		const ops = ctx.calls.map((c) => c.op);
		const firstAddToBatch = ops.indexOf('addToBatch');
		const secondAddToBatch = ops.indexOf('addToBatch', firstAddToBatch + 1);
		const firstDispose = ops.indexOf('disposeSequence');
		const secondDispose = ops.indexOf('disposeSequence', firstDispose + 1);
		assert.ok(firstDispose < firstAddToBatch, 'first disposeSequence must precede first addToBatch');
		assert.ok(secondDispose > firstAddToBatch, 'second disposeSequence must run after the first decode');
		assert.ok(secondDispose < secondAddToBatch, 'second disposeSequence must precede second addToBatch');
	});

	it('always decodes at seq=0, pos=0 (single-sequence context contract — #embedOne never advances position)', async () => {
		const ctx = fakeContext();
		await decodeAndEmbed(ctx, Uint32Array.from([7, 8]));
		await decodeAndEmbed(ctx, Uint32Array.from([9]));

		const addToBatchCalls = ctx.calls.filter((c) => c.op === 'addToBatch');
		assert.deepEqual(
			addToBatchCalls.map((c) => [c.seq, c.pos]),
			[
				[0, 0],
				[0, 0],
			]
		);
	});

	it('propagates a failed cache eviction instead of silently decoding over stale KV-cache state', async () => {
		const ctx = fakeContext();
		ctx.disposeSequence = () => {
			// Mirrors the real AddonContext::DisposeSequence: throws synchronously
			// (not a rejected promise) when the native llama_memory_seq_rm call fails.
			throw new Error('Failed to dispose sequence');
		};
		await assert.rejects(() => decodeAndEmbed(ctx, Uint32Array.from([1])), /Failed to dispose sequence/);
	});

	it('returns an L2-normalized vector built from the context embedding', async () => {
		const ctx = {
			disposeSequence() {},
			initBatch() {},
			addToBatch() {},
			async decodeBatch() {},
			getEmbedding: () => Float64Array.from([3, 4]), // magnitude 5
		};
		const { vector, tokens } = await decodeAndEmbed(ctx, Uint32Array.from([1, 2, 3]));
		assert.equal(tokens, 3);
		assert.ok(Math.abs(Math.hypot(...vector) - 1) < 1e-6, 'expected a unit vector');
		assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
		assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
	});
});

describe('download verification and lock recovery', () => {
	const originalFetch = globalThis.fetch;

	function sha256(content) {
		return createHash('sha256').update(content).digest('hex');
	}

	beforeEach(() => {
		_models.fixture = {
			repo: 'test/fixture',
			file: 'fixture.gguf',
			revision: '0123456789abcdef0123456789abcdef01234567',
			size: 16,
			sha256: sha256('fake-model-bytes'),
		};
	});

	function fakeFetch(content) {
		globalThis.fetch = async () => new Response(content);
	}

	afterEach(() => {
		globalThis.fetch = originalFetch;
		delete _models.fixture;
	});

	function downloadDir(t) {
		const dir = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		t.after(() => rm(dir, { recursive: true }));
		return dir;
	}

	function gatedResponse(first, last) {
		const paused = Promise.withResolvers();
		const gate = Promise.withResolvers();
		const stream = new ReadableStream(
			{
				start(controller) {
					controller.enqueue(Buffer.from(first));
				},
				async pull(controller) {
					paused.resolve();
					await gate.promise;
					controller.enqueue(Buffer.from(last));
					controller.close();
				},
			},
			{ highWaterMark: 0 }
		);
		return { response: new Response(stream), paused: paused.promise, release: gate.resolve };
	}

	async function checkedDownload(dir) {
		const result = await downloadModel(dir, 'fixture');
		assert.equal(result, join(dir, 'fixture.gguf'));
		const bytes = readFileSync(result);
		assert.equal(bytes.length, _models.fixture.size);
		assert.equal(sha256(bytes), _models.fixture.sha256);
		assert.equal(bytes.toString(), 'fake-model-bytes');
	}

	it('hashes and writes the first chunk from the pinned revision before requesting the next', async (t) => {
		const dir = downloadDir(t);
		const chunks = gatedResponse('fake-model-', 'bytes');
		const update = t.mock.method(Hash.prototype, 'update');
		globalThis.fetch = async (url) => {
			assert.equal(url, `https://huggingface.co/test/fixture/resolve/${_models.fixture.revision}/fixture.gguf`);
			return chunks.response;
		};
		const download = checkedDownload(dir);
		try {
			await Promise.race([chunks.paused, download]);
			const [part] = readdirSync(dir).filter((name) => name.endsWith('.part'));
			assert.match(part, /^fixture\.gguf\.\d+\.[0-9a-f]{32}\.part$/);
			assert.equal(part.split('.')[2], String(process.pid));
			assert.equal(readFileSync(join(dir, part), 'utf8'), 'fake-model-');
			assert.equal(readFileSync(join(dir, 'fixture.gguf.downloading')).length, 0);
			assert.ok(!readdirSync(dir).includes('fixture.gguf'));
			assert.deepEqual(
				update.mock.calls.map((call) => call.arguments[0]),
				[Buffer.from('fake-model-')]
			);
		} finally {
			chunks.release();
			await download;
		}
		assert.deepEqual(readdirSync(dir), ['fixture.gguf']);
	});

	for (const [title, replacementFirst, corrupt] of [
		['publishes verified bytes when the original finishes first', false, false],
		['publishes verified bytes in two requests when the replacement finishes first', true, false],
		['keeps the verified file when the replacement fails verification after publication', false, true],
	]) {
		it(title, async (t) => {
			const dir = downloadDir(t);
			const first = gatedResponse('fake-model-', 'bytes');
			const second = gatedResponse('fake-', corrupt ? 'model-byteS' : 'model-bytes');
			const responses = [first.response, second.response];
			let requests = 0;
			globalThis.fetch = async () => responses[requests++];

			const a = checkedDownload(dir);
			let b;
			try {
				await Promise.race([first.paused, a]);
				for (const name of readdirSync(dir)) utimesSync(join(dir, name), 1, 1);
				b = corrupt
					? assert.rejects(downloadModel(dir, 'fixture'), /does not match the pinned revision/)
					: checkedDownload(dir);
				await Promise.race([second.paused, b]);
				assert.ok(!readdirSync(dir).includes('fixture.gguf'));
				if (replacementFirst) {
					second.release();
					await b;
					first.release();
					await a;
				} else {
					first.release();
					await a;
					second.release();
					await b;
				}
				assert.equal(requests, 2);
				assert.equal(readFileSync(join(dir, 'fixture.gguf'), 'utf8'), 'fake-model-bytes');
				assert.deepEqual(readdirSync(dir), ['fixture.gguf']);
			} finally {
				first.release();
				second.release();
				await Promise.allSettled([a, b]);
			}
		});
	}

	it('skips the fetch if the model appears during lock acquisition', async (t) => {
		const dir = downloadDir(t);
		globalThis.fetch = async () => assert.fail('unexpected download');
		const download = checkedDownload(dir);
		writeFileSync(join(dir, 'fixture.gguf'), 'fake-model-bytes');
		await download;
		assert.deepEqual(readdirSync(dir), ['fixture.gguf']);
	});

	it('sweeps a stale part after process exit and keeps fresh and unrelated files', async (t) => {
		const dir = downloadDir(t);
		const child = spawnSync(process.execPath, ['-e', '']);
		assert.equal(child.status, 0);
		const suffix = `${child.pid}.${'a'.repeat(32)}.part`;
		const old = `fixture.gguf.${suffix}`;
		const other = `other.gguf.${suffix}`;
		const unrelated = `fixture.gguf.${child.pid}.abc.part`;
		const fresh = `fixture.gguf.${child.pid}.${'b'.repeat(32)}.part`;
		const padded = `fixture.gguf.0${child.pid}.${'a'.repeat(32)}.part`;
		for (const name of [old, other, unrelated, padded]) {
			writeFileSync(join(dir, name), 'old');
			utimesSync(join(dir, name), 1, 1);
		}
		writeFileSync(join(dir, fresh), 'fresh');
		fakeFetch('fake-model-bytes');
		await checkedDownload(dir);
		assert.deepEqual(readdirSync(dir).sort(), ['fixture.gguf', fresh, other, unrelated, padded].sort());
	});

	it('keeps stale parts of live owners without probing its own pid', async (t) => {
		const dir = downloadDir(t);
		const parts = [process.pid, process.ppid].map((pid) => `fixture.gguf.${pid}.${'a'.repeat(32)}.part`);
		for (const name of parts) {
			writeFileSync(join(dir, name), 'old');
			utimesSync(join(dir, name), 1, 1);
		}
		const kill = t.mock.method(process, 'kill');
		fakeFetch('fake-model-bytes');
		await checkedDownload(dir);
		assert.deepEqual(readdirSync(dir).sort(), ['fixture.gguf', ...parts].sort());
		assert.deepEqual(
			kill.mock.calls.map((call) => call.arguments),
			[[process.ppid, 0]]
		);
	});

	for (const code of ['EPERM', 'EINVAL']) {
		it(`keeps stale parts whose owner probe fails with ${code}`, async (t) => {
			const dir = downloadDir(t);
			const part = `fixture.gguf.${process.ppid}.${'b'.repeat(32)}.part`;
			writeFileSync(join(dir, part), 'old');
			utimesSync(join(dir, part), 1, 1);
			const kill = t.mock.method(process, 'kill', () => {
				throw Object.assign(new Error(`probe failed: ${code}`), { code });
			});
			fakeFetch('fake-model-bytes');
			await checkedDownload(dir);
			assert.deepEqual(
				kill.mock.calls.map((call) => call.arguments),
				[[process.ppid, 0]]
			);
			assert.ok(readdirSync(dir).includes(part));
		});
	}

	it('refreshes an aged lock on the next chunk so another worker waits', async (t) => {
		const dir = downloadDir(t);
		const paused = Promise.withResolvers();
		const resume = Promise.withResolvers();
		let now = Date.now();
		t.mock.method(Date, 'now', () => now);
		async function* body() {
			yield Buffer.from('fake-');
			utimesSync(join(dir, 'fixture.gguf.downloading'), 1, 1);
			now += 2000;
			yield Buffer.from('model-');
			paused.resolve();
			await resume.promise;
			yield Buffer.from('bytes');
		}
		let requests = 0;
		globalThis.fetch = async () => (++requests === 1 ? { ok: true, body: body() } : new Response('fake-model-bytes'));
		const a = checkedDownload(dir);
		await Promise.race([paused.promise, a]);
		const waiting = Promise.withResolvers();
		const { open } = fsPromises;
		t.mock.method(fsPromises, 'open', async (file, flags) => {
			try {
				return await open(file, flags);
			} catch (err) {
				waiting.resolve(err.code);
				throw err;
			}
		});
		const b = checkedDownload(dir);
		try {
			assert.equal(await Promise.race([waiting.promise, b]), 'EEXIST');
			assert.equal(requests, 1);
		} finally {
			resume.resolve();
			await Promise.all([a, b]);
		}
	});

	it('preserves the replacement file when a displaced request fails', async (t) => {
		const dir = downloadDir(t);
		const lock = join(dir, 'fixture.gguf.downloading');
		const started = Promise.withResolvers();
		const stalled = Promise.withResolvers();
		const current = gatedResponse('fake-model-', 'bytes');
		globalThis.fetch = async () => {
			started.resolve();
			return stalled.promise;
		};
		const displaced = downloadModel(dir, 'fixture');
		await started.promise;
		utimesSync(lock, 1, 1);
		globalThis.fetch = async () => current.response;
		const owner = checkedDownload(dir);
		await current.paused;
		fakeFetch('fake-model-bytes');
		stalled.resolve(new Response('bad'));
		try {
			await assert.rejects(displaced, /does not match the pinned revision/);
			const parts = readdirSync(dir).filter((name) => name.endsWith('.part'));
			assert.equal(parts.length, 1);
			assert.equal(readFileSync(join(dir, parts[0]), 'utf8'), 'fake-model-');
		} finally {
			current.release();
			await owner;
		}
		assert.deepEqual(readdirSync(dir), ['fixture.gguf']);
	});

	it('rejects same-size corruption and removes the partial file', async (t) => {
		const dir = downloadDir(t);
		fakeFetch('fake-model-byteS');
		await assert.rejects(downloadModel(dir, 'fixture'), (err) => {
			assert.ok(err.message.includes('harper-fabric-embeddings'));
			assert.ok(err.message.includes('fixture.gguf for fixture'));
			assert.ok(err.message.includes(`pinned revision ${_models.fixture.revision}`));
			assert.ok(err.message.includes(`expected sha256 ${sha256('fake-model-bytes')} (16 bytes)`));
			assert.ok(err.message.includes(`got ${sha256('fake-model-byteS')} (16 bytes)`));
			assert.ok(err.message.includes('Retry'));
			assert.ok(err.message.includes('report'));
			return true;
		});
		assert.deepEqual(readdirSync(dir), []);
	});

	it('preserves the mismatch when staging cleanup fails', async (t) => {
		const dir = downloadDir(t);
		const { unlink } = fsPromises;
		let injected = false;
		t.mock.method(fsPromises, 'unlink', async (file) => {
			if (file.endsWith('.part')) {
				injected = true;
				throw new Error('cleanup failed');
			}
			return unlink(file);
		});
		fakeFetch('fake-model-byteS');
		await assert.rejects(downloadModel(dir, 'fixture'), /does not match the pinned revision/);
		assert.ok(injected);
		const remaining = readdirSync(dir);
		assert.equal(remaining.length, 1);
		assert.ok(remaining[0].endsWith('.part'));
	});

	function failStagingClose(t) {
		const { open } = fsPromises;
		const closed = [];
		t.mock.method(fsPromises, 'open', async (file, flags) => {
			const handle = await open(file, flags);
			const close = handle.close.bind(handle);
			handle.close = async () => {
				await close();
				closed.push(file);
				if (file.endsWith('.part')) throw new Error('staging close failed');
			};
			return handle;
		});
		return closed;
	}

	it('preserves the mismatch when staging close fails', async (t) => {
		const dir = downloadDir(t);
		const closed = failStagingClose(t);
		fakeFetch('fake-model-byteS');
		await assert.rejects(downloadModel(dir, 'fixture'), /does not match the pinned revision/);
		assert.equal(closed.length, 2);
		assert.deepEqual(readdirSync(dir), []);
	});

	it('rejects without publishing when staging close fails', async (t) => {
		const dir = downloadDir(t);
		const closed = failStagingClose(t);
		fakeFetch('fake-model-bytes');
		await assert.rejects(downloadModel(dir, 'fixture'), /staging close failed/);
		assert.equal(closed.length, 2);
		assert.deepEqual(readdirSync(dir), []);
	});

	it('rejects extra bytes even when the digest matches', async (t) => {
		const dir = downloadDir(t);
		const extra = 'fake-model-bytes!';
		_models.fixture.sha256 = sha256(extra);
		fakeFetch(extra);
		await assert.rejects(downloadModel(dir, 'fixture'), (err) => {
			assert.ok(err.message.includes(`expected sha256 ${_models.fixture.sha256} (16 bytes)`));
			assert.ok(err.message.includes(`got ${_models.fixture.sha256} (17 bytes)`));
			return true;
		});
		assert.deepEqual(readdirSync(dir), []);
	});

	it('rejects a short response even when the digest matches', async (t) => {
		const dir = downloadDir(t);
		const short = 'fake-model-byte';
		_models.fixture.sha256 = sha256(short);
		fakeFetch(short);
		await assert.rejects(downloadModel(dir, 'fixture'), (err) => {
			assert.ok(err.message.includes(`expected sha256 ${_models.fixture.sha256} (16 bytes)`));
			assert.ok(err.message.includes(`got ${_models.fixture.sha256} (15 bytes)`));
			return true;
		});
		assert.deepEqual(readdirSync(dir), []);
	});

	it('reclaims a stale .downloading lock left by a dead worker', async () => {
		const dir = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		try {
			// Backdate the lock to simulate a worker killed before cleanup.
			const lockFile = join(dir, 'fixture.gguf.downloading');
			writeFileSync(lockFile, '');
			const past = new Date(Date.now() - 120_000);
			utimesSync(lockFile, past, past);

			fakeFetch('fake-model-bytes');
			const result = await downloadModel(dir, 'fixture');
			assert.equal(result, join(dir, 'fixture.gguf'));
			assert.equal(readFileSync(result, 'utf8'), 'fake-model-bytes');
		} finally {
			await rm(dir, { recursive: true });
		}
	});

	it('sends an HF token as a bearer when the env var is set, none otherwise', async () => {
		const savedToken = process.env.HF_TOKEN;
		const savedHub = process.env.HUGGING_FACE_HUB_TOKEN;
		const seen = [];
		globalThis.fetch = async (url, init) => {
			seen.push(init?.headers?.authorization);
			return new Response('fake-model-bytes');
		};
		const dir1 = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		const dir2 = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		try {
			// Clear the fallback var too, or a developer machine that exports it
			// makes the no-token half of this test fail spuriously.
			delete process.env.HUGGING_FACE_HUB_TOKEN;
			process.env.HF_TOKEN = 'hf_unit_test_token';
			await downloadModel(dir1, 'fixture');
			delete process.env.HF_TOKEN;
			await downloadModel(dir2, 'fixture');
			assert.deepEqual(seen, ['Bearer hf_unit_test_token', undefined]);
		} finally {
			if (savedToken === undefined) delete process.env.HF_TOKEN;
			else process.env.HF_TOKEN = savedToken;
			if (savedHub !== undefined) process.env.HUGGING_FACE_HUB_TOKEN = savedHub;
			await rm(dir1, { recursive: true });
			await rm(dir2, { recursive: true });
		}
	});

	it('a 403 without a token hints at HF_TOKEN', async () => {
		const savedToken = process.env.HF_TOKEN;
		const savedHub = process.env.HUGGING_FACE_HUB_TOKEN;
		globalThis.fetch = async () => new Response('denied', { status: 403, statusText: 'Forbidden' });
		const dir = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		try {
			delete process.env.HF_TOKEN;
			delete process.env.HUGGING_FACE_HUB_TOKEN;
			await assert.rejects(() => downloadModel(dir, 'nomic-embed-text'), /403.*set HF_TOKEN/s);
		} finally {
			if (savedToken !== undefined) process.env.HF_TOKEN = savedToken;
			if (savedHub !== undefined) process.env.HUGGING_FACE_HUB_TOKEN = savedHub;
			await rm(dir, { recursive: true });
		}
	});

	it('a waiting worker takes over when the downloader fails without producing a file', async () => {
		const dir = mkdtempSync(join(tmpdir(), 'hfe-test-'));
		try {
			const lockFile = join(dir, 'fixture.gguf.downloading');
			writeFileSync(lockFile, '');
			// Simulate the winning worker dying: lock vanishes, no final file appears
			setTimeout(() => unlinkSync(lockFile), 300);

			fakeFetch('fake-model-bytes');
			const result = await downloadModel(dir, 'fixture');
			assert.equal(readFileSync(result, 'utf8'), 'fake-model-bytes');
		} finally {
			await rm(dir, { recursive: true });
		}
	});
});

// ─── Integration tests (need MODEL_PATH env var) ───────────────────────────

const MODEL_PATH = process.env.MODEL_PATH;
const ADDON_PATH = process.env.ADDON_PATH || undefined;

describe('embedding generation', { skip: !MODEL_PATH }, () => {
	before(async () => {
		await init({ modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4 });
	});

	after(async () => {
		await dispose();
	});

	it('returns the embedding dimensionality', () => {
		const dims = dimensions();
		assert.ok(dims > 0, `Expected positive dimensions, got ${dims}`);
	});

	it('generates an embedding vector', async () => {
		const vec = await embed('Hello world');
		assert.ok(Array.isArray(vec), 'Expected array');
		assert.ok(vec.length > 0, 'Expected non-empty vector');

		// Should be L2-normalized (magnitude ≈ 1.0)
		const mag = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
		assert.ok(Math.abs(mag - 1.0) < 0.01, `Expected unit vector, magnitude = ${mag}`);
	});

	it('returns empty array for empty input', async () => {
		const vec = await embed('');
		assert.deepEqual(vec, []);
	});

	it('produces different vectors for different inputs', async () => {
		const v1 = await embed('Cats are great pets');
		const v2 = await embed('Quantum mechanics is complex');

		// Cosine similarity should be < 1.0 for unrelated texts
		let dot = 0;
		for (let i = 0; i < v1.length; i++) dot += v1[i] * v2[i];
		assert.ok(dot < 0.95, `Expected dissimilar vectors, cosine = ${dot}`);
	});

	it('produces similar vectors for similar inputs', async () => {
		const v1 = await embed('The cat sat on the mat');
		const v2 = await embed('A cat was sitting on a mat');

		let dot = 0;
		for (let i = 0; i < v1.length; i++) dot += v1[i] * v2[i];
		assert.ok(dot > 0.7, `Expected similar vectors, cosine = ${dot}`);
	});

	it('handles concurrent embed() calls without crashing', async () => {
		const texts = Array.from({ length: 15 }, (_, i) => `Concurrent test message ${i}`);
		const results = await Promise.all(texts.map((t) => embed(t)));

		assert.equal(results.length, 15);
		for (const vec of results) {
			assert.ok(vec.length > 0, 'Expected non-empty vector');
			const mag = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
			assert.ok(Math.abs(mag - 1.0) < 0.01, `Expected unit vector, magnitude = ${mag}`);
		}
	});

	it('embedBatch returns vectors for all inputs', async () => {
		const texts = ['First text', 'Second text', 'Third text'];
		const results = await embedBatch(texts);

		assert.equal(results.length, 3);
		for (const vec of results) {
			assert.ok(vec.length > 0, 'Expected non-empty vector');
		}
	});

	it('embedBatch returns empty array for empty input', async () => {
		const results = await embedBatch([]);
		assert.deepEqual(results, []);
	});

	it('embeds inputs longer than the default 512 n_ubatch without crashing', async () => {
		// Natural English at ~0.3 tokens/char → ~3KB tokenizes well past the old
		// n_ubatch default of 512. Pre-fix this triggered GGML_ASSERT and killed
		// the host process; post-fix it embeds normally (batchSize defaults to
		// contextSize = 2048).
		const longText = 'The quick brown fox jumps over the lazy dog. '.repeat(70);
		const vec = await embed(longText);
		assert.ok(vec.length > 0, 'Expected non-empty vector for long input');
		const mag = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
		assert.ok(Math.abs(mag - 1.0) < 0.01, `Expected unit vector, magnitude = ${mag}`);
	});
});

// Separate describe with its own init/dispose so we can exercise the
// explicit-small-batchSize truncation path without tearing down the shared
// context used by the tests above.
describe('embedding truncation with small batchSize', { skip: !MODEL_PATH }, () => {
	before(async () => {
		// First dispose any init from the prior describe block's before() —
		// node:test runs describes sequentially so the prior `after` will have
		// already fired, but we guard anyway.
		await dispose().catch(() => {});
		await init({ modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4, batchSize: 64, contextSize: 2048 });
	});

	after(async () => {
		await dispose();
	});

	it('truncates oversized input instead of aborting the process', async () => {
		// 70 repetitions ≈ 600+ tokens, well over batchSize=64. Pre-fix: crash.
		// Post-fix: truncate to 62 body tokens + BOS/EOS.
		const longText = 'The quick brown fox jumps over the lazy dog. '.repeat(70);
		const vec = await embed(longText);
		assert.ok(vec.length > 0, 'Expected non-empty vector after truncation');
	});
});

// The prefix assertions only hold for nomic models (others get no prefix, so
// document and query vectors are identical). CI's integration model is nomic.
const NOMIC_MODEL = MODEL_PATH ? /nomic-embed-text/i.test(basename(MODEL_PATH)) : false;

describe('register backend embed (integration)', { skip: !MODEL_PATH }, () => {
	const originalModels = globalThis.models;
	let spec;
	let engine;

	before(async () => {
		globalThis.models = {
			defineBackend(s) {
				spec = s;
				return s;
			},
			registerBackend() {},
		};
		engine = await register({
			logicalName: 'default',
			kind: 'embedding',
			config: { modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4 },
		});
	});

	after(async () => {
		if (originalModels === undefined) delete globalThis.models;
		else globalThis.models = originalModels;
		if (engine) await engine.dispose();
	});

	it('embeds through the models-backend contract', async () => {
		const result = await spec.embed('Hello world', { inputType: 'document' });
		assert.equal(result.status, 'completed');
		assert.equal(result.output.length, 1);
		assert.ok(result.output[0] instanceof Float32Array, 'Expected Float32Array output');
		assert.ok(result.output[0].length > 0, 'Expected non-empty vector');
		const mag = Math.sqrt(result.output[0].reduce((s, v) => s + v * v, 0));
		assert.ok(Math.abs(mag - 1.0) < 0.01, `Expected unit vector, magnitude = ${mag}`);
		assert.ok(result.usage.embeddingTokens > 0, 'Expected a token count');
		assert.ok(result.usage.latencyMs >= 0, 'Expected a latency measurement');
	});

	it('accepts string[] input and returns one vector per input', async () => {
		const result = await spec.embed(['first text', 'second text'], {});
		assert.equal(result.output.length, 2);
	});

	it('applies nomic task prefixes: document and query vectors differ', { skip: !NOMIC_MODEL }, async () => {
		const [doc] = (await spec.embed('sailing ships across the ocean', { inputType: 'document' })).output;
		const [query] = (await spec.embed('sailing ships across the ocean', { inputType: 'query' })).output;
		let dot = 0;
		for (let i = 0; i < doc.length; i++) dot += doc[i] * query[i];
		assert.ok(dot < 0.999, `Expected the task prefix to shift the vector, cosine = ${dot}`);
	});

	it('rejects a pre-aborted signal without decoding', async () => {
		const controller = new AbortController();
		controller.abort();
		await assert.rejects(() => spec.embed('never embedded', { signal: controller.signal }));
	});
});

describe('prompt templates (integration)', { skip: !MODEL_PATH }, () => {
	let engine;

	function cosine(a, b) {
		let dot = 0;
		for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
		return dot;
	}

	before(() => {
		engine = new EmbeddingEngine({
			modelPath: MODEL_PATH,
			addonPath: ADDON_PATH,
			threads: 4,
			templates: {
				query: 'Instruct: {task}\nQuery: {text}',
				defaults: { task: 'retrieve relevant passages' },
			},
		});
	});

	after(async () => {
		if (engine) await engine.dispose();
	});

	it('a query template with a default task shifts the vector vs passthrough', async () => {
		const text = 'sailing ships across the ocean';
		const {
			vectors: [plain],
		} = await engine.embedMany([text]);
		const {
			vectors: [templated],
		} = await engine.embedMany([text], { inputType: 'query' });
		assert.ok(cosine(plain, templated) < 0.999, 'expected the template to change the embedding');
	});

	it('a per-call task overrides the default (distinct vectors)', async () => {
		const text = 'sailing ships across the ocean';
		const {
			vectors: [byDefault],
		} = await engine.embedMany([text], { inputType: 'query' });
		const {
			vectors: [byTask],
		} = await engine.embedMany([text], { inputType: 'query', task: 'classify the sentiment of the passage' });
		assert.ok(cosine(byDefault, byTask) < 0.999, 'expected the task override to change the embedding');
	});

	it('omitted inputType is passthrough even with templates declared (compat contract)', async () => {
		const text = 'byte identical passthrough check';
		const plainEngine = new EmbeddingEngine({ modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4 });
		try {
			const {
				vectors: [withTemplates],
			} = await engine.embedMany([text]);
			const {
				vectors: [without],
			} = await plainEngine.embedMany([text]);
			assert.ok(cosine(withTemplates, without) > 0.99999, 'expected identical embeddings for omitted inputType');
		} finally {
			await plainEngine.dispose();
		}
	});

	it('modelName construction (production path) applies registry templates equal to manual prefixing', async () => {
		// The models-backend config constructs via modelName in production —
		// this is the registry-template branch every other test bypasses via
		// modelPath. Registry-templated document embed must match embedding the
		// hand-prefixed legacy string through passthrough.
		const registryEngine = new EmbeddingEngine({
			modelsDir: dirname(MODEL_PATH),
			modelName: 'nomic-embed-text',
			addonPath: ADDON_PATH,
			threads: 4,
		});
		try {
			const text = 'registry template production path';
			const {
				vectors: [viaRegistry],
			} = await registryEngine.embedMany([text], { inputType: 'document' });
			const {
				vectors: [viaManual],
			} = await registryEngine.embedMany([`search_document: ${text}`]);
			assert.ok(
				cosine(viaRegistry, viaManual) > 0.9999,
				'registry-template output should match the hand-prefixed legacy string'
			);
		} finally {
			await registryEngine.dispose();
		}
	});

	it('an unrecognized inputType is passthrough, not a crash', async () => {
		const text = 'unrecognized input type check';
		const {
			vectors: [plain],
		} = await engine.embedMany([text]);
		const {
			vectors: [weird],
		} = await engine.embedMany([text], { inputType: 'toString' });
		assert.ok(cosine(plain, weird) > 0.99999, 'expected passthrough for an unrecognized inputType');
	});

	it('a document side without a template falls through to the legacy nomic prefix', async () => {
		// engine's templates declare only `query`; MODEL_PATH is a nomic file, so
		// inputType: 'document' should hit the name-regex fallback and differ from passthrough.
		const text = 'fallback check for the document side';
		const {
			vectors: [plain],
		} = await engine.embedMany([text]);
		const {
			vectors: [doc],
		} = await engine.embedMany([text], { inputType: 'document' });
		assert.ok(cosine(plain, doc) < 0.999, 'expected the legacy prefix fallback to apply');
	});
});

describe('engine dispose during in-flight embed (integration)', { skip: !MODEL_PATH }, () => {
	it('dispose() drains the queue instead of freeing the native context under a decode', async () => {
		const engine = new EmbeddingEngine({ modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4 });
		// Warm up so the next embed goes straight to a native decode
		await engine.embedMany(['warmup']);
		const inflight = engine.embedMany(['some text to embed', 'and some more text']);
		const disposal = engine.dispose();
		const result = await inflight;
		assert.equal(result.vectors.length, 2);
		await disposal;
		await assert.rejects(() => engine.embedMany(['after dispose']), /disposed/);
	});
});

// A second (or third) decode on the same EmbeddingEngine instance is exactly
// the repro from issue #8: pre-fix, #embedOne always decoded seq=0/pos=0
// without evicting the prior decode's KV-cache cells, so the SECOND decode on
// one instance hard-aborted the host process (not a thrown/catchable error —
// these tests would kill the `node --test` worker outright pre-fix, not fail
// an assertion).
//
// One shared `engine` for the repro assertions (rather than a fresh instance
// per `it`) so this describe block: (a) mirrors the real repro shape — many
// decodes accumulating on ONE instance, not just two, and (b) keeps this
// suite's total native-context count low. Constructing a `llama_context` is
// process-wide state on the Metal backend (see the module doc comment on
// `acquireBinding`); a separate, unrelated resource-exhaustion bug in
// node-llama-cpp's Metal backend (`GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS)`
// in ggml-backend.cpp, hit after ~8 `AddonContext` constructions in one
// process — the same "Metal-backend-leak on repeated engine construction"
// noted in the #5 probe script) means stacking many *additional* real
// contexts onto an already-long integration suite can abort for a reason
// that has nothing to do with issue #8. Not fixed here — orthogonal, Mac/
// Metal-only, and CI runs Linux (no Metal backend), so it doesn't gate CI.
describe('sequential embeds on one engine instance (issue #8 repro)', { skip: !MODEL_PATH }, () => {
	let engine;

	before(() => {
		engine = new EmbeddingEngine({ modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4 });
	});

	after(async () => {
		if (engine) await engine.dispose();
	});

	it('embeds 3 texts sequentially via one embedMany([a, b, c]) call without aborting', async () => {
		const { vectors } = await engine.embedMany(['first text', 'second text', 'third text']);
		assert.equal(vectors.length, 3);
		for (const vec of vectors) {
			assert.ok(vec.length > 0, 'expected a non-empty vector');
			const mag = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
			assert.ok(Math.abs(mag - 1.0) < 0.01, `expected unit vector, magnitude = ${mag}`);
		}
	});

	it('two SEPARATE embedMany([single]) calls back-to-back on the same instance do not abort', async () => {
		// The other #8 repro shape: two separate embedMany() calls on the same
		// engine (not one call with multiple texts) — this hard-aborted the host
		// process pre-fix. `engine` already carries 3 prior decodes into this test.
		const first = await engine.embedMany(['fourth text']);
		const second = await engine.embedMany(['fifth text']);
		assert.equal(first.vectors.length, 1);
		assert.equal(second.vectors.length, 1);
		assert.ok(first.vectors[0].length > 0);
		assert.ok(second.vectors[0].length > 0);
	});

	it('an embed on this (already 5-decodes-deep) instance is byte-identical to a fresh single-embed engine', async () => {
		// Guards against a fix that stops the abort but silently corrupts later
		// decodes' output (wrong sequence cleared, or an over-eager clear that
		// also wipes something it shouldn't). A vector produced on the shared,
		// heavily-reused `engine` must match a brand-new engine's vector for the
		// same text.
		const text = 'sailing ships across the ocean';
		const {
			vectors: [reused],
		} = await engine.embedMany([text]);

		const fresh = new EmbeddingEngine({ modelPath: MODEL_PATH, addonPath: ADDON_PATH, threads: 4 });
		try {
			const {
				vectors: [single],
			} = await fresh.embedMany([text]);
			assert.equal(reused.length, single.length);
			let dot = 0;
			for (let i = 0; i < reused.length; i++) dot += reused[i] * single[i];
			assert.ok(dot > 0.99999, `expected byte-identical (cosine ~1.0) vectors, got cosine = ${dot}`);
		} finally {
			await fresh.dispose();
		}
	});
});

// ─── GGUF pooling verification (issue #12) ─────────────────────────────────

describe('gguf pooling verification', () => {
	// Synthetic GGUF builders — header + metadata KVs per the GGUF v3 spec.
	const u32 = (n) => {
		const b = Buffer.alloc(4);
		b.writeUInt32LE(n);
		return b;
	};
	const u64 = (n) => {
		const b = Buffer.alloc(8);
		b.writeBigUInt64LE(BigInt(n));
		return b;
	};
	const str = (s) => {
		const body = Buffer.from(s, 'utf8');
		return Buffer.concat([u64(body.length), body]);
	};
	const kvStr = (key, value) => Buffer.concat([str(key), u32(8), str(value)]);
	const kvU32 = (key, value) => Buffer.concat([str(key), u32(4), u32(value)]);
	const kvI32 = (key, value) => {
		const b = Buffer.alloc(4);
		b.writeInt32LE(value);
		return Buffer.concat([str(key), u32(5), b]);
	};
	const kvF32 = (key, value) => {
		const b = Buffer.alloc(4);
		b.writeFloatLE(value);
		return Buffer.concat([str(key), u32(6), b]);
	};
	const kvBool = (key, value) => Buffer.concat([str(key), u32(7), Buffer.from([value ? 1 : 0])]);
	const kvStrArray = (key, values) =>
		Buffer.concat([str(key), u32(9), u32(8), u64(values.length), ...values.map((v) => str(v))]);
	const kvU32Array = (key, values) =>
		Buffer.concat([str(key), u32(9), u32(4), u64(values.length), ...values.map((v) => u32(v))]);
	const buildGguf = (kvs, { magic = 0x46554747, version = 3 } = {}) =>
		Buffer.concat([u32(magic), u32(version), u64(0), u64(kvs.length), ...kvs]);

	let dir;
	before(() => {
		dir = mkdtempSync(join(tmpdir(), 'hfe-gguf-'));
	});
	after(async () => {
		await rm(dir, { recursive: true, force: true });
	});
	const write = (name, buffer) => {
		const p = join(dir, name);
		writeFileSync(p, buffer);
		return p;
	};

	it('reads architecture and pooling_type', async () => {
		const p = write('qwen3.gguf', buildGguf([kvStr('general.architecture', 'qwen3'), kvU32('qwen3.pooling_type', 3)]));
		assert.deepEqual(await readGgufPooling(p), { architecture: 'qwen3', poolingType: 3 });
	});

	it('matches the pooling key by suffix regardless of key order', async () => {
		const p = write('order.gguf', buildGguf([kvU32('bert.pooling_type', 1), kvStr('general.architecture', 'bert')]));
		assert.deepEqual(await readGgufPooling(p), { architecture: 'bert', poolingType: 1 });
	});

	it('skips unrelated values of every shape, including tokenizer-style string arrays', async () => {
		const p = write(
			'noisy.gguf',
			buildGguf([
				kvStr('general.name', 'test model'),
				kvF32('bert.rope.freq_base', 10000),
				kvBool('bert.attention.causal', false),
				kvStrArray('tokenizer.ggml.tokens', ['<s>', '</s>', 'hello', 'world', 'éé']),
				kvU32Array('bert.layer_sizes', [768, 768, 768]),
				kvStr('general.architecture', 'bert'),
				kvI32('bert.pooling_type', 2),
			])
		);
		assert.deepEqual(await readGgufPooling(p), { architecture: 'bert', poolingType: 2 });
	});

	it('reports absent pooling metadata as undefined, not an error', async () => {
		const p = write('bare.gguf', buildGguf([kvStr('general.architecture', 'bert')]));
		assert.deepEqual(await readGgufPooling(p), { architecture: 'bert' });
	});

	it('rejects a non-GGUF file', async () => {
		const p = write('bad.gguf', buildGguf([], { magic: 0xdeadbeef }));
		await assert.rejects(() => readGgufPooling(p), /Not a GGUF file/);
	});

	it('rejects unsupported GGUF versions', async () => {
		const p = write('v1.gguf', buildGguf([], { version: 1 }));
		await assert.rejects(() => readGgufPooling(p), /Unsupported GGUF version 1/);
	});

	it('rejects a truncated file', async () => {
		const whole = buildGguf([kvStr('general.architecture', 'qwen3'), kvU32('qwen3.pooling_type', 3)]);
		const p = write('truncated.gguf', whole.subarray(0, whole.length - 6));
		await assert.rejects(() => readGgufPooling(p), /Unexpected end of file/);
	});

	it('assertDeclaredPooling passes on a match', async () => {
		const p = write('match.gguf', buildGguf([kvStr('general.architecture', 'qwen3'), kvU32('qwen3.pooling_type', 3)]));
		await assertDeclaredPooling(p, 'last');
	});

	it('assertDeclaredPooling names both sides on a mismatch', async () => {
		const p = write('mismatch.gguf', buildGguf([kvStr('general.architecture', 'bert'), kvU32('bert.pooling_type', 1)]));
		await assert.rejects(() => assertDeclaredPooling(p, 'last'), /declares pooling 'mean'.*expects 'last'/);
	});

	it('assertDeclaredPooling fails loudly when the model declares nothing', async () => {
		const p = write('undeclared.gguf', buildGguf([kvStr('general.architecture', 'bert')]));
		await assert.rejects(() => assertDeclaredPooling(p, 'last'), /declares no bert\.pooling_type/);
	});

	it('engine constructor rejects a pooling typo at registration time', () => {
		assert.throws(
			() => new EmbeddingEngine({ modelPath: '/nonexistent.gguf', pooling: 'means' }),
			/Unknown pooling 'means'/
		);
	});
});
