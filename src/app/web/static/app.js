const uploadForm = document.getElementById("uploadForm");
const localForm = document.getElementById("localForm");
const videoFile = document.getElementById("videoFile");
const userAudioFile = document.getElementById("userAudioFile");
const noiseStrength = document.getElementById("noiseStrength");
const noiseVal = document.getElementById("noiseVal");
const progressBox = document.getElementById("progressBox");
const progressStage = document.getElementById("progressStage");
const progressPct = document.getElementById("progressPct");
const progressFill = document.getElementById("progressFill");
const errorBanner = document.getElementById("errorBanner");
const resultsContainer = document.getElementById("resultsContainer");

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    uploadForm.classList.toggle("active", target === "upload");
    localForm.classList.toggle("active", target === "local");
  });
});

videoFile.addEventListener("change", () => {
  document.getElementById("videoFileName").textContent =
    videoFile.files[0]?.name || "Klik atau seret video (.mp4, .mkv, .mov, .webm)";
});

userAudioFile.addEventListener("change", () => {
  document.getElementById("userAudioFileName").textContent =
    userAudioFile.files[0]?.name || "Klik atau seret rekaman suara pengguna (.wav, .mp3, .m4a)";
});

noiseStrength.addEventListener("input", () => {
  noiseVal.textContent = Number(noiseStrength.value).toFixed(2);
});

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
}

async function pollJob(jobId) {
  progressBox.classList.remove("hidden");
  resultsContainer.classList.add("hidden");

  while (true) {
    const res = await fetch(`/api/jobs/${jobId}`);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Gagal mengambil status pemrosesan.");
    }
    const pct = Math.round(data.progress || 0);
    progressPct.textContent = `${pct}%`;
    progressFill.style.width = `${pct}%`;
    progressStage.textContent = data.stage || "Memproses...";

    if (data.status === "completed" && data.report) {
      renderReport(data.report);
      return;
    }
    if (data.status === "failed") {
      throw new Error(data.error || "Terjadi kesalahan saat memproses file.");
    }
    await new Promise((r) => setTimeout(r, 900));
  }
}

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  hideError();
  const btn = document.getElementById("submitUploadBtn");
  btn.disabled = true;
  try {
    const fd = new FormData(uploadForm);
    const res = await fetch("/api/jobs", { method: "POST", body: fd });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Gagal mengunggah file.");
    await pollJob(job.job_id);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
  }
});

localForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  hideError();
  try {
    const payload = {
      video_path: document.getElementById("localVideoPath").value.trim(),
      user_audio_path: document.getElementById("localAudioPath").value.trim() || null,
      separation_backend: document.getElementById("localSepBackend").value,
      whisper_backend: document.getElementById("localWhisperBackend").value,
      noise_reduction_strength: Number(noiseStrength.value),
    };
    const res = await fetch("/api/jobs/local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Gagal memulai job lokal.");
    await pollJob(job.job_id);
  } catch (err) {
    showError(err.message);
  }
});

function kv(k, v) {
  return `<div class="kv-item"><span class="kv-k">${k}</span><span class="kv-v">${v}</span></div>`;
}

function fileUrl(jobId, fname) {
  return `/api/jobs/${jobId}/files/${encodeURIComponent(fname)}`;
}

function renderReport(r) {
  resultsContainer.classList.remove("hidden");
  const jid = r.job_id;
  document.getElementById("jobIdBadge").textContent = `Job ID: ${jid} | ${r.programming_language}`;

  // Showcase Media Bersih
  const vUrl = fileUrl(jid, r.noise_isolation.clean_video_file);
  const mixUrl = fileUrl(jid, r.noise_isolation.clean_video_audio_file);
  const usrUrl = fileUrl(jid, r.noise_isolation.clean_user_voice_file);
  const noiUrl = fileUrl(jid, r.noise_isolation.isolated_noise_file);

  document.getElementById("cleanVideoPlayer").src = vUrl;
  document.getElementById("downloadCleanVideo").href = vUrl;
  document.getElementById("cleanMixPlayer").src = mixUrl;
  document.getElementById("downloadCleanMix").href = mixUrl;
  document.getElementById("cleanUserPlayer").src = usrUrl;
  document.getElementById("downloadCleanUser").href = usrUrl;
  document.getElementById("noisePlayer").src = noiUrl;
  document.getElementById("downloadNoise").href = noiUrl;

  // 3. Pemisahan 4 Kategori
  document.getElementById("sepBackendTag").textContent = r.category_separation.backend_used;
  const labelMap = {
    suara_pengguna: "Suara Pengguna",
    suara_musik: "Suara Musik",
    suara_game: "Suara Game",
    suara_lainnya: "Suara Lainnya",
  };
  const barsHtml = Object.entries(r.category_separation.categories_energy_percent)
    .map(([k, pct]) => `
      <div class="bar-row">
        <span>${labelMap[k] || k}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, pct)}%"></div></div>
        <span>${pct}%</span>
      </div>
    `)
    .join("");
  document.getElementById("categoryBars").innerHTML = barsHtml;

  const stemsHtml = Object.entries(r.category_separation.stem_files)
    .map(([k, fname]) => {
      const u = fileUrl(jid, fname);
      return `
        <div class="mini-card">
          <h4>${labelMap[k] || k}</h4>
          <audio controls src="${u}" class="audio-player"></audio>
          <a href="${u}" download class="btn-link">Unduh ${fname}</a>
        </div>
      `;
    })
    .join("");
  document.getElementById("stemsGrid").innerHTML = stemsHtml;

  // 4. Overlap & Noise
  const ov = r.overlap_isolation;
  let ovHtml = `<p>${ov.summary}</p><div class="kv-list">
    ${kv("Status Tumpang-Tindih / Ganda", ov.overlap_or_duplicate_detected ? "Terdeteksi & Diisolasi" : "Tunggal / Bersih")}
    ${kv("Jumlah Sumber Suara Pengguna Akhir", `${ov.final_user_voice_sources_count} Sumber`)}
    ${kv("Metode Isolasi", ov.isolation_method)}
    ${kv("Korelasi Gema / Delay", ov.echo_delay_ms ? `${ov.echo_delay_ms} ms (r=${ov.echo_correlation})` : `Tidak ada (r=${ov.echo_correlation})`)}
  </div>`;
  if (ov.removed_secondary_file) {
    const ru = fileUrl(jid, ov.removed_secondary_file);
    ovHtml += `<div class="mini-card" style="margin-top:0.8rem">
      <h4>Suara Sekunder / Tumpukan yang Dibuang</h4>
      <audio controls src="${ru}" class="audio-player"></audio>
    </div>`;
  }
  document.getElementById("overlapSummaryBox").innerHTML = ovHtml;

  const ni = r.noise_isolation;
  document.getElementById("noiseSummaryBox").innerHTML = `
    <p>${ni.summary}</p>
    <div class="kv-list">
      ${kv("SNR Sebelum -> Sesudah", `${ni.snr_before_db} dB -> ${ni.snr_after_db} dB (${ni.snr_improvement_db >= 0 ? "+" : ""}${ni.snr_improvement_db} dB)`)}
      ${kv("Noise Floor Sebelum -> Sesudah", `${ni.noise_floor_before_dbfs} dBFS -> ${ni.noise_floor_after_dbfs} dBFS`)}
      ${kv("Frekuensi Hum Dipotong", ni.hum_frequencies_removed_hz.length ? ni.hum_frequencies_removed_hz.join(", ") + " Hz" : "Tidak terdeteksi hum AC")}
      ${kv("Penurunan Noise", `${ni.noise_reduction_db} dB`)}
    </div>
  `;

  // 1a, 1b, 1c Teknis & Kualitas
  const vt = r.video_technical;
  const vq = r.video_quality;
  document.getElementById("videoTechQualBox").innerHTML = `
    <div class="kv-list">
      ${kv("Durasi Total", `${vt.duration_formatted} (${vt.duration_seconds}s)`)}
      ${kv("Durasi Aktif vs Statis", `${vt.active_visual_seconds}s aktif / ${vt.static_visual_seconds}s statis`)}
      ${kv("Resolusi & FPS", `${vt.width}x${vt.height} (${vt.aspect_ratio}) @ ${vt.fps} fps`)}
      ${kv("Codec & Bitrate", `${vt.video_codec} / ${vt.video_bitrate_kbps} kbps`)}
      ${kv("Skor Kualitas Video", `${vq.overall_score}/100 (${vq.quality_grade})`)}
      ${kv("Ketajaman & Kontras", `Tajam ${vq.sharpness_score}/100 | RMS ${vq.contrast_rms}`)}
      ${kv("Noise Visual & Blok Kompresi", `Sigma ${vq.visual_noise_sigma} | Blok ${vq.compression_blockiness}`)}
      ${kv("Scene Cut & Gerakan", `${vt.scene_cut_timestamps.length} potongan | Gerak ${vt.mean_motion_score}%`)}
    </div>
    <ul style="margin:0.7rem 0 0 1.1rem;font-size:0.86rem;color:var(--muted)">
      ${vq.diagnostics.map((d) => `<li>${d}</li>`).join("")}
    </ul>
  `;

  // 1d Warna Video
  const vc = r.video_color;
  document.getElementById("videoColorBox").innerHTML = `
    <p>${vc.summary}</p>
    <div class="kv-list">
      ${kv("Temperatur Warna", vc.color_temperature)}
      ${kv("Tingkat Saturasi", vc.saturation_level)}
      ${kv("Mood Kecerahan", vc.brightness_mood)}
      ${kv("Rata-rata RGB", vc.mean_rgb.join(", "))}
    </div>
    <div class="palette-row">
      ${vc.dominant_colors.map((c) => `
        <div class="swatch">
          <div class="swatch-color" style="background:${c.hex_code}"></div>
          <div><strong>${c.color_name}</strong><br/><span style="color:var(--muted)">${c.hex_code} (${c.percentage}%)</span></div>
        </div>
      `).join("")}
    </div>
  `;

  // 1f Pengguna & Aktivitas
  const ub = r.user_behavior;
  document.getElementById("userBehaviorBox").innerHTML = `
    <p>${ub.narrative_summary}</p>
    <div class="kv-list">
      ${kv("Aktivitas Utama", ub.primary_user_activity)}
      ${kv("Mode Kamera", `${ub.camera_layout_mode}${ub.webcam_region ? " (" + ub.webcam_region + ")" : ""}`)}
      ${kv("Jenis Konten Layar", ub.screen_content_type)}
      ${kv("Gerakan Kepala & Tangan", `${ub.head_motion_level} | ${ub.hand_gesture_activity}`)}
    </div>
    <div style="margin-top:0.7rem">
      ${ub.activity_timeline.map((t) => `<div class="timeline-item"><strong>[${t.start}s - ${t.end}s] ${t.activity}:</strong> ${t.details}</div>`).join("")}
    </div>
  `;

  // 1e Pembahasan Video
  const dc = r.discussion;
  document.getElementById("discussionBox").innerHTML = `
    <p>${dc.discussion_summary}</p>
    <div class="kv-list">
      ${kv("Bahasa & Nada Bicara", `${dc.detected_language} | ${dc.tone_or_emotion}`)}
      ${kv("Backend Transkripsi", dc.transcription_backend)}
    </div>
    <div style="margin:0.6rem 0">${dc.keywords.map((k) => `<span class="badge">#${k}</span>`).join("")}</div>
    <div class="transcript-box">${
      dc.segments.length
        ? dc.segments.map((s) => `<div><strong>[${s.start}s-${s.end}s]</strong> ${s.text}</div>`).join("")
        : (dc.full_transcript || "Tidak ada teks ucapan yang terdeteksi.")
    }</div>
  `;

  // 1g Audio dalam Video
  const va = r.video_audio;
  document.getElementById("videoAudioBox").innerHTML = `
    <div class="kv-list">
      ${kv("Status Kualitas Audio", va.audio_quality_verdict)}
      ${kv("Loudness & Peak", `${va.metrics.lufs_integrated} LUFS | Peak ${va.metrics.peak_dbfs} dBFS`)}
      ${kv("SNR & Noise Floor", `${va.metrics.estimated_snr_db} dB | Floor ${va.metrics.noise_floor_dbfs} dBFS`)}
      ${kv("Rasio Aktivitas Ucapan", `${(va.metrics.speech_activity_ratio * 100).toFixed(1)}%`)}
    </div>
    <ul style="margin:0.7rem 0 0 1.1rem;font-size:0.86rem;color:var(--muted)">
      ${va.notes.map((n) => `<li>${n}</li>`).join("")}
    </ul>
  `;

  // 2 Rekaman Audio Pengguna
  const ur = r.user_recording;
  document.getElementById("userAudioBox").innerHTML = ur
    ? `<div class="kv-list">
        ${kv("File Rekaman", ur.file_name)}
        ${kv("Kualitas Rekaman", ur.quality_verdict)}
        ${kv("Register & Pitch (F0)", `${ur.voice_register} (${ur.fundamental_freq_median_hz} Hz)`)}
        ${kv("Kemiripan ke Audio Video", `${(ur.similarity_to_video_speech * 100).toFixed(1)}%`)}
        ${kv("SNR & Loudness", `${ur.metrics.estimated_snr_db} dB | ${ur.metrics.lufs_integrated} LUFS`)}
        ${kv("Offset Sinkronisasi", ur.sync_offset_seconds !== null ? `${ur.sync_offset_seconds} detik` : "Tidak ada offset dominan")}
      </div>
      ${ur.transcript ? `<div class="transcript-box" style="margin-top:0.7rem"><strong>Transkrip Rekaman Pengguna:</strong><br/>${ur.transcript}</div>` : ""}`
    : `<p style="color:var(--muted)">Tidak ada file rekaman suara pengguna terpisah yang diunggah; sistem mengekstrak voiceprint otomatis dari pembicara utama di dalam video.</p>`;
}
