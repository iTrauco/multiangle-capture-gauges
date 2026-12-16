// tailair-lock: put every connected OBSBOT Tail Air and Tiny 2 into the filming
// checklist state, then read each item back.
//
//   tailair-lock           lock, then verify (text)
//   tailair-lock --check   verify only, text (read-only, changes nothing)
//   tailair-lock --json    verify only + full camera details, one JSON object per line (read-only)
//   tailair-lock --lock-json  lock, then the same JSON
//   tailair-lock --list    one line per camera: serial<TAB>node<TAB>name<TAB>model (read-only)
//
// Exit 0 when every camera passes every check, 1 otherwise, 2 when none is found.
// Checklist: video mode, standard lens (zoom 1.0x, Tiny 2 FOV 86 deg: no crop),
// no gesture or AI zoom, gesture record off, HDR off, fixed frame rate (Tail Air).
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <chrono>
#include <unistd.h>
#include <dev/devs.hpp>

static FILE *out;
static void quiet(int32_t, const char *, va_list, void *) {}
static int fails = 0;

struct Row { std::string item; int ok; std::string got; }; // ok: 1 pass, 0 fail, -1 info
struct Kv { std::string key, val; };
static std::vector<Row> rows;
static std::vector<Kv> details;

static void row(const char *item, bool ok, const std::string &got) { rows.push_back({item, ok ? 1 : 0, got}); if (!ok) fails++; }
static void info(const char *item, const std::string &got) { rows.push_back({item, -1, got}); }
static void kv(const char *k, const std::string &v) { details.push_back({k, v}); }
static std::string fmt(const char *f, ...) {
	char b[160]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}
static std::string esc(const std::string &s) {
	std::string r;
	for (char c : s) { if (c == '"' || c == '\\') r += '\\'; if ((unsigned char)c >= 0x20) r += c; }
	return r;
}

static const char *model(ObsbotProductType p) {
	switch (p) {
	case ObsbotProdTailAir: return "tailair";
	case ObsbotProdTiny2: return "tiny2";
	case ObsbotProdTiny2Lite: return "tiny2lite";
	default: return nullptr;
	}
}

static void set(const char *name, int rc) { if (rc != 0) info(fmt("set %s", name).c_str(), fmt("returned %d", rc)); }

static void lock(std::shared_ptr<Device> &d, bool tail) {
	set("zoom 1.0", d->cameraSetZoomAbsoluteR(1.0f));
	set("gesture zoom off", d->aiSetGestureZoomR(false));
	set("gesture dynamic zoom off", d->aiSetGestureDynamicZoomR(false));
	set("ai auto zoom off", d->aiSetAiAutoZoomR(false));
	set("hdr off", d->cameraSetWdrR(Device::DevWdrModeNone));
	if (tail) set("gesture record off", d->aiSetGestureRecord(false));
	else set("fov 86 (no crop)", d->cameraSetFovU(Device::FovType86));
	// (gesture snapshot off is not sent: it returns -1 on Tail Air fw 5.0.9.20 and 5.0.13.17)
	std::this_thread::sleep_for(std::chrono::milliseconds(1500));
}

static const char *size_name(unsigned s) {
	switch (s) { case 0: return "1280x720"; case 1: return "1920x1080"; case 2: return "2704x1520"; case 3: return "3840x2160"; default: return "?"; }
}
static const char *flick(unsigned f) { return f == 0 ? "off" : f == 1 ? "50 Hz" : f == 2 ? "60 Hz" : "auto"; }
static const char *temp(unsigned t) { return t == 0 ? "normal" : t == 1 ? "WARNING" : "ERROR"; }

static void verify(std::shared_ptr<Device> &d, bool tail) {
	Device::CameraStatus st{};
	if (d->cameraGetCameraStatusU(st) != 0) { row("status read", false, "cameraGetCameraStatusU failed"); return; }
	float zoom = -1;
	d->cameraGetZoomAbsoluteR(zoom);

	float xyz[3] = {0, 0, 0};
	if (d->gimbalGetAttitudeInfoR(xyz) == 0) kv("gimbal pan / tilt", fmt("%.1f / %.1f deg", xyz[2], xyz[1]));
	int32_t focus = -1; bool af = false;
	if (d->cameraGetFocusAbsolute(focus, af) == 0) kv("focus", af ? "auto" : fmt("manual %d", focus));
	int32_t em = -1;
	if (d->cameraGetExposureModeR(em) == 0) kv("exposure mode", fmt("%d", em));
	int32_t mf = -1;
	if (d->cameraGetMirrorFlipR(mf) == 0) kv("mirror / flip", fmt("%d", mf));
	Device::DevWhiteBalanceType wbt = Device::DevWhiteBalanceAuto; int32_t wbp = 0;
	if (d->cameraGetWhiteBalanceR(wbt, wbp) == 0) kv("white balance", wbt == Device::DevWhiteBalanceAuto ? "auto" : fmt("type %d, %d K", (int)wbt, wbp));
	int32_t af2 = -1;
	if (d->cameraGetAntiFlickR(af2) == 0) kv("anti-flicker", flick(af2));

	if (tail) {
		auto &t = st.tail_air;
		row("video mode", t.work_mode == 0, t.work_mode == 0 ? "REC" : "not REC");
		row("zoom 1.0x", std::fabs(zoom - 1.0f) < 0.01f && t.digi_zoom_ratio <= 100, fmt("zoom %.2fx, digital ratio %u", zoom, t.digi_zoom_ratio));
		int32_t wdr = -1;
		d->cameraGetWdrR(wdr);
		row("hdr off", wdr == 0 && t.media_flags.hdr == 0, fmt("wdr %d, hdr flag %u", wdr, t.media_flags.hdr));
		row("fixed frame rate", t.media_flags.exp_fix_rate == 1, t.media_flags.exp_fix_rate ? "fixed" : "auto (may drop in low light)");

		kv("battery", fmt("%u%%%s", t.battery.capacity, t.battery.charging ? " charging" : ""));
		kv("cpu / lens temp", fmt("%s / %s", temp(t.misc_status.cpu_temp_status), temp(t.misc_status.lens_temp_status)));
		kv("sd card", t.online_status.sd_insert ? fmt("inserted, status %u", t.sd_status) : "none");
		const char *usb[] = {"idle", "UVC+UAC", "UVC+RNDIS", "RNDIS", "MTP", "mass storage", "host"};
		kv("usb mode", t.usb_status < 7 ? usb[t.usb_status] : "?");
		kv("on-camera rec size", fmt("%s @ %u fps", size_name(t.recording_size), t.sensor_fps));
		kv("ndi/rtsp size", size_name(t.ndi_rtsp_size));
		kv("hdmi", t.media_running.hdmi_plugin ? fmt("connected, %s", size_name(t.hdmi_size)) : "not connected");
		kv("on-camera recording", t.media_running.record_status == 0 ? "idle" : t.media_running.record_status == 2 ? "RUNNING" : "starting/stopping");
		kv("anti-flicker (status)", flick(t.media_flags.anti_flick));
		kv("ae lock / face ae", fmt("%s / %s", t.media_flags.ae_lock ? "on" : "off", t.media_flags.face_ae ? "on" : "off"));
		kv("af mode", t.media_flags.af_mode == 1 ? "AF-C" : t.media_flags.af_mode == 2 ? "AF-S" : t.media_flags.af_mode == 3 ? "MF" : "?");
		kv("color temp", fmt("%u K", t.color_temp));
		kv("image b/c/s/sharp", fmt("%u / %u / %u / %u", t.brightness, t.contrast, t.saturation, t.sharpness));
		const char *style[] = {"standard", "text", "landscape", "portrait", "nightscape", "film"};
		kv("image style", t.style < 6 ? style[t.style] : "custom");
		kv("ai track type", fmt("%u", t.ai_type));
		kv("portrait flag", t.media_flags.portrait ? "1 (camera-side rotation on)" : "0");
		kv("auto sleep", t.auto_sleep_time ? fmt("%d", t.auto_sleep_time) : "off");
		kv("mic / remote / poe", fmt("%s / %s / %s", t.online_status.audio_attached ? "yes" : "no",
					      t.online_status.remote_attached ? "yes" : "no", t.online_status.poe_attached ? "yes" : "no"));
		Device::DevVideoEncoderFormat enc = Device::DevVideoEncoderAuto;
		const char *encn[] = {"auto", "H.264", "H.265", "MJPEG", "AV1", "NDI full"};
		if (d->cameraGetMainVideoEncoderFormatR(enc) == 0) kv("on-camera encoder", (int)enc < 6 ? encn[(int)enc] : "?");
		bool ael = false;
		if (d->cameraGetAELockR(ael) == 0) kv("ae lock (getter)", ael ? "on" : "off");
		uint32_t imin = 0, imax = 0;
		if (d->cameraGetISOLimitR(imin, imax) == 0) kv("iso limit", fmt("%u - %u", imin, imax));
	} else {
		auto &t = st.tiny;
		row("zoom 1.0x", std::fabs(zoom - 1.0f) < 0.01f && t.zoom_ratio == 0, fmt("zoom %.2fx, ratio %u/100", zoom, t.zoom_ratio));
		row("fov 86 (no crop)", t.fov == 0, t.fov == 0 ? "86 wide" : t.fov == 1 ? "78 (crop)" : t.fov == 2 ? "65 (crop)" : "unknown");
		row("hdr off", t.hdr == 0, fmt("hdr %u", t.hdr));
		info("voice control", fmt("bits 0x%02x (zoom by voice if set)", t.voice_ctrl));
		kv("ai mode / sub", fmt("%u / %u", t.ai_mode, t.ai_sub_mode));
		kv("fps (status)", fmt("%u", t.fps));
		kv("sleeping", t.sleep_micro ? "yes" : "no");
		kv("face ae / face af", fmt("%s / %s", t.face_ae ? "on" : "off", t.face_auto_focus ? "on" : "off"));
		kv("orientation flag", t.vertical ? "portrait" : "landscape");
	}

	Device::AiStatus ai{};
	if (d->aiGetAiStatusR(&ai) == 0) {
		row("gesture zoom off", !ai.gesture_zoom, ai.gesture_zoom ? "on" : "off");
		row("gesture dynamic zoom off", !ai.gesture_dynamic_zoom, ai.gesture_dynamic_zoom ? "on" : "off");
		if (tail) row("gesture record off", !ai.gesture_record, ai.gesture_record ? "on" : "off");
	} else {
		row("ai status read", false, "aiGetAiStatusR failed");
	}
}

int main(int argc, char **argv) {
	std::string mode = argc > 1 ? argv[1] : "";
	bool list_only = mode == "--list";
	bool json = mode == "--json" || mode == "--lock-json";
	bool do_lock = mode == "" || mode == "--lock-json";
	int real = dup(STDOUT_FILENO);
	dup2(STDERR_FILENO, STDOUT_FILENO); // the SDK prints to stdout; keep ours clean
	out = fdopen(real, "w");
	dev_set_log_handler(quiet, nullptr);

	// Cameras appear over a few seconds; wait until the list is stable for 2 s (max 20 s).
	size_t last = 0; int stable = 0;
	for (int i = 0; i < 40 && stable < 4; i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
		size_t n = Devices::get().getDevList().size();
		if (n != last) { last = n; stable = 0; } else if (n) stable++;
	}

	int found = 0;
	for (auto &d : Devices::get().getDevList()) {
		const char *m = model(d->productType());
		if (!m) continue;
		bool tail = d->productType() == ObsbotProdTailAir;
		found++;
		if (list_only) {
			fprintf(out, "%s\t%s\t%s\t%s\n", d->devSn().c_str(), d->videoDevPath().c_str(), d->devName().c_str(), m);
			continue;
		}
		rows.clear(); details.clear();
		int before = fails;
		if (do_lock) lock(d, tail);
		verify(d, tail);
		if (json) {
			fprintf(out, "{\"sn\":\"%s\",\"name\":\"%s\",\"model\":\"%s\",\"fw\":\"%s\",\"node\":\"%s\",\"pass\":%s,\"checks\":[",
				esc(d->devSn()).c_str(), esc(d->devName()).c_str(), m, esc(d->devVersion()).c_str(),
				esc(d->videoDevPath()).c_str(), fails == before ? "true" : "false");
			for (size_t i = 0; i < rows.size(); i++)
				fprintf(out, "%s{\"item\":\"%s\",\"ok\":%d,\"got\":\"%s\"}", i ? "," : "", esc(rows[i].item).c_str(), rows[i].ok, esc(rows[i].got).c_str());
			fprintf(out, "],\"details\":[");
			for (size_t i = 0; i < details.size(); i++)
				fprintf(out, "%s[\"%s\",\"%s\"]", i ? "," : "", esc(details[i].key).c_str(), esc(details[i].val).c_str());
			fprintf(out, "]}\n");
		} else {
			fprintf(out, "%s  [%s]  sn %s  fw %s  %s\n", d->devName().c_str(), m, d->devSn().c_str(), d->devVersion().c_str(), d->videoDevPath().c_str());
			for (auto &r : rows)
				fprintf(out, "  %-24s %-5s %s\n", r.item.c_str(), r.ok == 1 ? "PASS" : r.ok == 0 ? "FAIL" : "", r.got.c_str());
		}
		fflush(out);
	}
	Devices::get().close();
	if (list_only) return found ? 0 : 2;
	if (!found) { if (!json) fprintf(out, "no camera found (is it on and plugged in?)\n"); return 2; }
	if (!json) fprintf(out, fails ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", fails);
	return fails ? 1 : 0;
}
