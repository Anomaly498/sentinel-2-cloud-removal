import { CHECKPOINT, OPTICAL_BANDS } from '../optical.js';
import { ServiceError, abortableDelay, throwIfAborted, isCancellation } from './errors.js';
import { createHttpClient } from './http.js';
import { evaluationKey, maskConfirmationKey } from '../evaluation.js';
const stages = ['upload', 'validation', 'preprocessing', 'inference', 'reconstruction', 'export'];
const invalid = (message, stage) => new ServiceError(message, { code: 'INVALID_RESPONSE', stage });
const equalBands = value => Array.isArray(value) && value.length === 13 && value.every((v, i) => v === OPTICAL_BANDS[i]);
const id = value => typeof value === 'string' && value.trim().length > 0;
function identity(data, context, stage) {
  if (data?.checkpoint !== CHECKPOINT || data?.clientSceneId !== context.clientSceneId || !id(data?.sceneId) || (context.sceneId && data.sceneId !== context.sceneId)) throw invalid('Service response does not match the scene or configured checkpoint.', stage);
}
export function reportedProgress(value) {
  if (!value || !Number.isFinite(value.completed) || !Number.isFinite(value.total) || value.total <= 0 || value.completed < 0 || value.completed > value.total || typeof value.unit !== 'string' || !value.unit.trim()) return null;
  return { completed: value.completed, total: value.total, unit: value.unit };
}
// Optional integration facade around the EXISTING Python implementation, not a new model.
export function createPythonBackend({ baseUrl, fetchImpl, pollIntervalMs = 1500, jobTimeoutMs = 1800000, requestTimeoutMs = 300000, credentials = 'omit', getToken, wait = abortableDelay }) {
  const request = createHttpClient({ baseUrl, fetchImpl, timeoutMs: requestTimeoutMs, credentials, getToken });
  async function job(path, body, stage, context, signal, emit, key) {
    let data = await request(path, { method: 'POST', body, stage, signal, idempotencyKey: key });
    const started = Date.now(); let jobId;
    while (true) {
      throwIfAborted(signal); identity(data, context, stage);
      if (!id(data.jobId) || (jobId && data.jobId !== jobId) || data.stage !== stage || !['pending', 'running', 'succeeded', 'failed', 'cancelled'].includes(data.status)) throw invalid('Invalid or mismatched job status response.', stage);
      jobId = data.jobId;
      const status = data.status;
      emit(stage, status, (typeof data.message === 'string' && data.message) || ({ pending: 'Queued by the Python service.', running: 'Python service reports this stage is running.', succeeded: 'Python service reports this stage succeeded.', failed: 'Python service reports this stage failed.', cancelled: 'Python service reports this stage was cancelled.' })[status], reportedProgress(data.progress));
      if (status === 'failed' || status === 'cancelled') throw new ServiceError(data.error?.message || 'The Python job did not complete.', { code: data.error?.code || (status === 'cancelled' ? 'SERVER_CANCELLED' : 'JOB_FAILED'), stage, requestId: data.error?.requestId });
      if (status === 'succeeded') return data.result;
      if (Date.now() - started >= jobTimeoutMs) throw new ServiceError('Stopped waiting for the job. Its final server status is unknown; check the backend before retrying.', { code: 'JOB_TIMEOUT', stage });
      await wait(pollIntervalMs, signal);
      data = await request(`v1/jobs/${encodeURIComponent(jobId)}`, { signal, stage });
    }
  }
  function emitter(onStage) { return (stage, status, message, progress = null) => { if (stages.includes(stage)) onStage({ stage, status, message, progress, source: 'service' }); }; }
  async function artifactFile(artifact, context, signal, stage) {
    if (!id(artifact?.id) || !id(artifact?.downloadPath) || !equalBands(artifact.bandOrder) || !/\.tiff?$/i.test(artifact.filename || '') || !Number.isInteger(artifact.width) || !Number.isInteger(artifact.height) || artifact.width <= 0 || artifact.height <= 0 || artifact.bands !== 13 || !id(artifact.crs)) throw invalid('Expected a georeferenced 13-band TIFF artifact in canonical optical order.', stage);
    if (artifact.runId !== context.runId) throw invalid('Artifact provenance does not match the completed run.', stage);
    const bytes = await request(artifact.downloadPath, { signal, binary: true, stage });
    const file = new File([bytes], artifact.filename.replace(/[\\/]/g, '_'), { type: 'image/tiff' });
    // Decode and inspect actual raster bytes. Metadata alone never proves a usable result.
    const { openEvaluationRaster } = await import('../evaluation.js');
    const raster = await openEvaluationRaster(file, 13, 'Service artifact');
    if (!raster.crs || !raster.transform || raster.width !== artifact.width || raster.height !== artifact.height || raster.crs !== artifact.crs) throw invalid('Artifact bytes do not match their geospatial metadata.', stage);
    throwIfAborted(signal);
    return file;
  }
  return {
    async reconstruct({ checkpoint, sceneId: clientSceneId, files, signal, onStage = () => {} }) {
      const emit = emitter(onStage); let current = 'upload';
      const context = { clientSceneId }; const requestKey = crypto.randomUUID();
      try {
        throwIfAborted(signal);
        if (checkpoint !== CHECKPOINT || !id(clientSceneId) || files?.length !== 13 || files.some(file => !(file instanceof Blob))) throw invalid('Exactly 13 ordered optical rasters and the configured checkpoint are required.', 'upload');
        const body = new FormData();
        body.append('manifest', JSON.stringify({ checkpoint, clientSceneId, bandOrder: [...OPTICAL_BANDS] }));
        OPTICAL_BANDS.forEach((band, i) => body.append(`band_${band}`, files[i], files[i].name));
        emit('upload', 'running', 'Sending the 13 original band rasters to the configured Python service.');
        const uploaded = await request('v1/scenes', { method: 'POST', body, signal, stage: 'upload', idempotencyKey: `${requestKey}:upload` });
        identity(uploaded, context, 'upload');
        if (uploaded.status !== 'succeeded' || !equalBands(uploaded.bandOrder)) throw invalid('The service did not acknowledge all 13 ordered files.', 'upload');
        context.sceneId = uploaded.sceneId; emit('upload', 'succeeded', 'Python service acknowledged all 13 optical files.');
        for (const stage of ['validation', 'preprocessing']) {
          current = stage; emit(stage, 'running', `Requesting ${stage} from the Python service; completion is not yet known.`);
          const result = await job(`v1/scenes/${encodeURIComponent(context.sceneId)}/${stage}`, { checkpoint, clientSceneId }, stage, context, signal, emit, `${requestKey}:${stage}`);
          if (stage === 'validation' && result?.valid !== true) throw invalid('The service did not confirm valid model inputs.', stage);
          if (stage === 'preprocessing') {
            if (!id(result?.preprocessingId) || !equalBands(result.bandOrder)) throw invalid('The service did not return a valid preprocessing receipt.', stage);
            context.preprocessingId = result.preprocessingId;
          }
        }
        current = 'inference'; emit(current, 'running', 'Submitting inference to the Python service; completion is not yet known.');
        const result = await job('v1/reconstructions', { checkpoint, clientSceneId, sceneId: context.sceneId, preprocessingId: context.preprocessingId }, current, context, signal, emit, `${requestKey}:inference`);
        if (!id(result?.runId)) throw invalid('The service did not return an inference run ID.', current);
        context.runId = result.runId; current = 'reconstruction'; emit(current, 'running', 'Retrieving and validating the actual reconstruction artifact.');
        const file = await artifactFile(result.artifact, context, signal, current);
        return { status: 'succeeded', checkpoint, sceneId: clientSceneId, runId: context.runId, file, backendSceneId: context.sceneId, artifactId: result.artifact.id };
      } catch (error) { emit(current, isCancellation(error) ? 'cancelled' : 'failed', error.message); throw error; }
    },
    async evaluate({ scene, processing, reference, mask, settings, signal, onProgress = () => {} }) {
      const context = {
        clientSceneId: scene?.id,
        sceneId: processing?.result?.backendSceneId,
        runId: processing?.runId,
      };
      if (!id(context.sceneId) || !id(context.runId) || !(reference?.file instanceof Blob)) {
        throw invalid('A successful inference, its scene identity, and an uploaded reference are required for Python evaluation.', 'evaluation');
      }
      throwIfAborted(signal);
      onProgress('Uploading evaluation reference to the Python evaluation service…');
      const body = new FormData();
      body.append('reference', reference.file, reference.file.name);
      body.append('client_scene_id', context.clientSceneId);
      body.append('reference_id', reference.id || '');
      body.append('mask_id', mask?.id || '');
      body.append('evaluation_key', evaluationKey({ scene, processing, reference, mask, settings }));
      body.append('band_order', JSON.stringify([...OPTICAL_BANDS]));
      body.append('reference_units', settings.units);
      body.append('reference_relationship', 'Caller-confirmed relationship; acquisition timing was not inferred.');
      body.append('data_range', String(settings.dataRange));
      for (const role of ['cloudy', 'reconstructed', 'reference']) {
  const apiRole = role === 'reconstructed' ? 'output' : role;

  body.append(`${apiRole}_scale`, String(settings[`${role}Scale`]));
  body.append(`${apiRole}_offset`, String(settings[`${role}Offset`]));
}
      const trustedMask = Boolean(
        mask?.file && settings.trustMask
        && settings.maskConfirmedFor === maskConfirmationKey(mask, settings)
      );
      if (trustedMask) {
        body.append('mask', mask.file, mask.file.name);
        body.append('cloud_value', String(settings.cloudValue));
        body.append('mask_provenance', `User-confirmed mask source and pixel convention: ${mask.name}; 0=clear, ${settings.cloudValue}=cloudy.`);
      }
      onProgress('Python is checking CRS, transform, dimensions, band order and mask semantics…');
      const response = await request(`v1/reconstructions/${encodeURIComponent(context.runId)}/evaluation`, {
        method: 'POST', body, signal, stage: 'evaluation',
      });
      throwIfAborted(signal);
      if (response?.available !== true || !response.report || response.report.provenance?.runId !== context.runId
          || response.report.provenance?.sceneId !== context.clientSceneId
          || response.report.provenance?.referenceId !== (reference.id || null)
          || response.report.provenance?.maskId !== (mask?.id || null)) {
        throw invalid('Python evaluation response is unavailable or does not match this scene, run and reference.', 'evaluation');
      }
      onProgress('Python evaluation completed from the uploaded raster values.');
      return response.report;
    },
    async exportGeoTiff({ scene, processing, signal, onStage = () => {} }) {
      const emit = emitter(onStage); const context = { clientSceneId: scene.id, sceneId: processing.result?.backendSceneId, runId: processing.runId };
      if (!id(context.sceneId) || !id(context.runId)) throw invalid('A successful service run is required for GeoTIFF export.', 'export');
      try {
        emit('export', 'running', 'Requesting GeoTIFF export from the Python service.');
        const result = await job(`v1/reconstructions/${encodeURIComponent(context.runId)}/exports`, { checkpoint: CHECKPOINT, clientSceneId: scene.id, sceneId: context.sceneId, format: 'GTiff' }, 'export', context, signal, emit, `${crypto.randomUUID()}:export`);
        emit('export', 'running', 'Retrieving and validating the exported GeoTIFF.');
        return await artifactFile(result?.artifact, context, signal, 'export');
      } catch (error) { emit('export', isCancellation(error) ? 'cancelled' : 'failed', error.message); throw error; }
    }
  };
}
