// 📟 Makers - YOLO Object Detection
// YOLO Object Detection - Go Gio (ONNX)
//
// Single-file Gio app: YOLO11 ONNX detection with Image / Video / Webcam / Folder modes.
// Runtime files (next to the executable or in the working folder):
//
//	yolo11n.onnx, onnxruntime.dll (Windows) / libonnxruntime.so (Linux, Android)
//	ffmpeg (video + webcam on desktop; or set FFMPEG_PATH)
package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"gioui.org/app"
	"gioui.org/f32"
	"gioui.org/font"
	"gioui.org/font/gofont"
	"gioui.org/layout"
	"gioui.org/op"
	"gioui.org/op/clip"
	"gioui.org/op/paint"
	"gioui.org/text"
	"gioui.org/unit"
	"gioui.org/widget"
	"gioui.org/widget/material"

	ort "github.com/yalue/onnxruntime_go"
	_ "golang.org/x/image/bmp"
	xdraw "golang.org/x/image/draw"
	xfont "golang.org/x/image/font"
	"golang.org/x/image/font/gofont/gobold"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
	_ "golang.org/x/image/webp"
)

const (
	appTitle   = "YOLO Object Detection - Go Gio (ONNX)"
	brandTitle = "Makers - YOLO Object Detection"
	nmsIoU     = 0.45
	videoFPS   = 30
)

var (
	imageExts = []string{".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
	videoExts = []string{".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".flv", ".m4v"}
)

var cocoNames = strings.Split("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush", ",")

func rgb(v uint32) color.NRGBA {
	return color.NRGBA{R: uint8(v >> 16), G: uint8(v >> 8), B: uint8(v), A: 255}
}

var (
	cBg     = rgb(0xF3F5FB)
	cCard   = rgb(0xFFFFFF)
	cBorder = rgb(0xDDE2F0)
	cText   = rgb(0x1E2440)
	cMuted  = rgb(0x6B7294)
	cIndigo = rgb(0x4F46E5)
	cViolet = rgb(0x7C3AED)
	cPink   = rgb(0xDB2777)
	cRose   = rgb(0xE11D48)
	cGreen  = rgb(0x059669)
	cAmber  = rgb(0xD97706)
	cSky    = rgb(0x0284C7)
	cSlate  = rgb(0x64748B)
	cStage  = rgb(0xEAEDF8)
	cWhite  = rgb(0xFFFFFF)
)

// ───────────────────────── Detector (ONNX Runtime) ─────────────────────────

type Detection struct {
	X1, Y1, X2, Y2, Score float32
	Class                 int
}

type Detector struct {
	session    *ort.AdvancedSession
	input      *ort.Tensor[float32]
	output     *ort.Tensor[float32]
	inW, inH   int
	nc, n      int
	transposed bool
	names      []string
}

func findORTLib() string {
	if p := os.Getenv("ONNXRUNTIME_LIB"); p != "" {
		return p
	}
	name := "libonnxruntime.so"
	switch runtime.GOOS {
	case "windows":
		name = "onnxruntime.dll"
	case "darwin":
		name = "libonnxruntime.dylib"
	case "android":
		return name // resolved by the Android loader from lib/<abi>/ in the APK
	}
	for _, d := range appDirs() {
		for _, p := range []string{filepath.Join(d, name), filepath.Join(d, "lib", name)} {
			if _, err := os.Stat(p); err == nil {
				return p
			}
		}
	}
	return name
}

func appDirs() []string {
	var dirs []string
	if exe, err := os.Executable(); err == nil {
		dirs = append(dirs, filepath.Dir(exe))
	}
	if wd, err := os.Getwd(); err == nil && wd != "/" {
		dirs = append(dirs, wd)
	}
	return dirs
}

func newDetector(model []byte) (*Detector, error) {
	ins, outs, err := ort.GetInputOutputInfoWithONNXData(model)
	if err != nil {
		return nil, fmt.Errorf("cannot read model: %w", err)
	}
	if len(ins) == 0 || len(outs) == 0 || len(outs[0].Dimensions) != 3 {
		return nil, errors.New("not a YOLO detection model (expected output [1, 4+classes, N])")
	}
	in, out := ins[0], outs[0]
	d := &Detector{inW: 640, inH: 640}
	if len(in.Dimensions) == 4 {
		if v := in.Dimensions[2]; v > 0 {
			d.inH = int(v)
		}
		if v := in.Dimensions[3]; v > 0 {
			d.inW = int(v)
		}
	}
	a, b := int(out.Dimensions[1]), int(out.Dimensions[2])
	if a <= 0 || b <= 0 { // dynamic export: assume COCO
		a, b = 84, (d.inH/8)*(d.inW/8)+(d.inH/16)*(d.inW/16)+(d.inH/32)*(d.inW/32)
	}
	c, n := a, b
	if a > b {
		c, n, d.transposed = b, a, true
	}
	if c < 5 || b == 6 {
		return nil, errors.New("unsupported output shape (export the model with nms=False)")
	}
	d.nc, d.n = c-4, n
	d.names = modelNames(model, d.nc)
	if d.input, err = ort.NewEmptyTensor[float32](ort.NewShape(1, 3, int64(d.inH), int64(d.inW))); err != nil {
		return nil, err
	}
	if d.output, err = ort.NewEmptyTensor[float32](ort.NewShape(1, int64(a), int64(b))); err != nil {
		d.input.Destroy()
		return nil, err
	}
	opts, err := ort.NewSessionOptions()
	if err != nil {
		opts = nil
	} else {
		defer opts.Destroy()
		_ = opts.SetIntraOpNumThreads(max(1, min(runtime.NumCPU(), 8)))
	}
	d.session, err = ort.NewAdvancedSessionWithONNXData(model, []string{in.Name}, []string{out.Name},
		[]ort.Value{d.input}, []ort.Value{d.output}, opts)
	if err != nil {
		d.input.Destroy()
		d.output.Destroy()
		return nil, fmt.Errorf("cannot create session: %w", err)
	}
	return d, nil
}

// modelNames reads the Ultralytics "names" metadata, falling back to COCO.
func modelNames(model []byte, nc int) []string {
	names := make([]string, nc)
	for i := range names {
		names[i] = fmt.Sprintf("class %d", i)
		if nc == len(cocoNames) {
			names[i] = cocoNames[i]
		}
	}
	md, err := ort.GetModelMetadataWithONNXData(model)
	if err != nil {
		return names
	}
	defer md.Destroy()
	s, ok, err := md.LookupCustomMetadataMap("names")
	if err != nil || !ok {
		return names
	}
	re := regexp.MustCompile(`(\d+):\s*(?:'([^']*)'|"([^"]*)")`)
	for _, m := range re.FindAllStringSubmatch(s, -1) {
		if i, err := strconv.Atoi(m[1]); err == nil && i < nc {
			names[i] = m[2] + m[3]
		}
	}
	return names
}

func (d *Detector) close() {
	d.session.Destroy()
	d.input.Destroy()
	d.output.Destroy()
}

// detect does letterbox + bilinear resize into the input tensor, runs, then decodes + NMS.
func (d *Detector) detect(src *image.RGBA, conf float32) ([]Detection, error) {
	sw, sh := src.Rect.Dx(), src.Rect.Dy()
	scale := min(float32(d.inW)/float32(sw), float32(d.inH)/float32(sh))
	nw := min(d.inW, max(1, int(math.Round(float64(sw)*float64(scale)))))
	nh := min(d.inH, max(1, int(math.Round(float64(sh)*float64(scale)))))
	padX, padY := (d.inW-nw)/2, (d.inH-nh)/2

	// Large photos are pre-shrunk with filtering, which keeps small objects cleaner.
	small := src
	if nw != sw || nh != sh {
		small = image.NewRGBA(image.Rect(0, 0, nw, nh))
		xdraw.ApproxBiLinear.Scale(small, small.Rect, src, src.Rect, xdraw.Src, nil)
	}
	data := d.input.GetData()
	for i := range data {
		data[i] = 114.0 / 255.0
	}
	plane := d.inW * d.inH
	for y := 0; y < nh; y++ {
		row := small.Pix[y*small.Stride:]
		o := (y+padY)*d.inW + padX
		for x := 0; x < nw; x++ {
			data[o+x] = float32(row[x*4]) / 255
			data[plane+o+x] = float32(row[x*4+1]) / 255
			data[2*plane+o+x] = float32(row[x*4+2]) / 255
		}
	}
	if err := d.session.Run(); err != nil {
		return nil, err
	}

	out := d.output.GetData()
	C, N := d.nc+4, d.n
	at := func(c, i int) float32 {
		if d.transposed {
			return out[i*C+c]
		}
		return out[c*N+i]
	}
	var cand []Detection
	for i := 0; i < N; i++ {
		best, bs := 0, float32(0)
		for c := 0; c < d.nc; c++ {
			if s := at(4+c, i); s > bs {
				best, bs = c, s
			}
		}
		if bs < conf {
			continue
		}
		cx, cy, w, h := at(0, i), at(1, i), at(2, i), at(3, i)
		det := Detection{
			X1:    min(max((cx-w/2-float32(padX))/scale, 0), float32(sw)),
			Y1:    min(max((cy-h/2-float32(padY))/scale, 0), float32(sh)),
			X2:    min(max((cx+w/2-float32(padX))/scale, 0), float32(sw)),
			Y2:    min(max((cy+h/2-float32(padY))/scale, 0), float32(sh)),
			Score: bs, Class: best,
		}
		if det.X2-det.X1 >= 1 && det.Y2-det.Y1 >= 1 {
			cand = append(cand, det)
		}
	}
	return nms(cand), nil
}

func nms(dets []Detection) []Detection {
	sort.Slice(dets, func(a, b int) bool { return dets[a].Score > dets[b].Score })
	var keep []Detection
next:
	for _, d := range dets {
		for _, k := range keep {
			iw := min(k.X2, d.X2) - max(k.X1, d.X1)
			ih := min(k.Y2, d.Y2) - max(k.Y1, d.Y1)
			if k.Class != d.Class || iw <= 0 || ih <= 0 {
				continue
			}
			inter := iw * ih
			if inter/((k.X2-k.X1)*(k.Y2-k.Y1)+(d.X2-d.X1)*(d.Y2-d.Y1)-inter) > nmsIoU {
				continue next
			}
		}
		if keep = append(keep, d); len(keep) >= 300 {
			break
		}
	}
	return keep
}

// ───────────────────────── Drawing boxes ─────────────────────────

var palette = []uint32{0xE11D48, 0x2563EB, 0x059669, 0xD97706, 0x7C3AED, 0x0891B2, 0xDB2777,
	0x65A30D, 0xEA580C, 0x4F46E5, 0x0D9488, 0xB91C1C, 0x9333EA, 0x0369A1, 0xA16207, 0x15803D}

func classColor(id int) color.NRGBA { return rgb(palette[id%len(palette)]) }

var (
	boxFont   *opentype.Font
	boxFontMu sync.Mutex
	faces     = map[int]xfont.Face{}
)

func annotate(src *image.RGBA, dets []Detection, names []string) *image.RGBA {
	out := image.NewRGBA(src.Rect)
	copy(out.Pix, src.Pix)
	if len(dets) == 0 {
		return out
	}
	boxFontMu.Lock()
	defer boxFontMu.Unlock()
	if boxFont == nil {
		boxFont, _ = opentype.Parse(gobold.TTF)
	}
	long := max(out.Rect.Dx(), out.Rect.Dy())
	size := max(15, long/45)
	face := faces[size]
	if face == nil {
		face, _ = opentype.NewFace(boxFont, &opentype.FaceOptions{Size: float64(size), DPI: 72})
		faces[size] = face
	}
	thick, pad := max(2, long/270), max(3, long/300)
	fill := func(r image.Rectangle, c color.Color) {
		draw.Draw(out, r.Intersect(out.Rect), image.NewUniform(c), image.Point{}, draw.Src)
	}
	asc, desc := face.Metrics().Ascent.Ceil(), face.Metrics().Descent.Ceil()
	for _, d := range dets {
		col := classColor(d.Class)
		r := image.Rect(int(d.X1), int(d.Y1), int(d.X2), int(d.Y2))
		fill(image.Rect(r.Min.X, r.Min.Y, r.Max.X, r.Min.Y+thick), col)
		fill(image.Rect(r.Min.X, r.Max.Y-thick, r.Max.X, r.Max.Y), col)
		fill(image.Rect(r.Min.X, r.Min.Y, r.Min.X+thick, r.Max.Y), col)
		fill(image.Rect(r.Max.X-thick, r.Min.Y, r.Max.X, r.Max.Y), col)
		label := fmt.Sprintf("%s %.0f%%", names[d.Class], d.Score*100)
		w, h := xfont.MeasureString(face, label).Ceil()+2*pad, asc+desc+2*pad
		x, y := max(0, min(r.Min.X, out.Rect.Dx()-w)), r.Min.Y-h
		if y < 0 {
			y = r.Min.Y
		}
		fill(image.Rect(x, y, x+w, y+h), col)
		dr := xfont.Drawer{Dst: out, Src: image.White, Face: face, Dot: fixed.P(x+pad, y+pad+asc)}
		dr.DrawString(label)
	}
	return out
}

func toRGBA(img image.Image) *image.RGBA {
	b := img.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(dst, dst.Rect, image.White, image.Point{}, draw.Src)
	draw.Draw(dst, dst.Rect, img, b.Min, draw.Over)
	return dst
}

func loadImage(path string) (*image.RGBA, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	return toRGBA(img), nil
}

func saveImage(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".jpg" || ext == ".jpeg" {
		err = jpeg.Encode(f, img, &jpeg.Options{Quality: 95})
	} else {
		err = png.Encode(f, img)
	}
	return errors.Join(err, f.Close())
}

// ───────────────────────── ffmpeg streaming ─────────────────────────

func findFFmpeg() string {
	if p := os.Getenv("FFMPEG_PATH"); p != "" {
		return p
	}
	name := "ffmpeg"
	if runtime.GOOS == "windows" {
		name = "ffmpeg.exe"
	}
	for _, d := range appDirs() {
		p := filepath.Join(d, name)
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	p, _ := exec.LookPath("ffmpeg")
	return p
}

// hideConsole stops console windows flashing on Windows (reflection keeps one-file portability).
func hideConsole(cmd *exec.Cmd) {
	if runtime.GOOS != "windows" {
		return
	}
	attr := &syscall.SysProcAttr{}
	v := reflect.ValueOf(attr).Elem()
	if f := v.FieldByName("HideWindow"); f.IsValid() {
		f.SetBool(true)
	}
	if f := v.FieldByName("CreationFlags"); f.IsValid() {
		f.SetUint(0x08000000) // CREATE_NO_WINDOW
	}
	cmd.SysProcAttr = attr
}

func ffmpegOutput(args ...string) string {
	ff := findFFmpeg()
	if ff == "" {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, ff, args...)
	hideConsole(cmd)
	out, _ := cmd.CombinedOutput() // probing commands exit non-zero by design
	return string(out)
}

func probeDuration(path string) float64 {
	m := regexp.MustCompile(`Duration: (\d+):(\d+):([\d.]+)`).FindStringSubmatch(ffmpegOutput("-hide_banner", "-i", path))
	if m == nil {
		return 0
	}
	h, _ := strconv.ParseFloat(m[1], 64)
	mi, _ := strconv.ParseFloat(m[2], 64)
	s, _ := strconv.ParseFloat(m[3], 64)
	return h*3600 + mi*60 + s
}

type Camera struct {
	Name, Dev string
	Num       int
}

func scanCameras() []Camera {
	var cams []Camera
	switch runtime.GOOS {
	case "windows":
		out := ffmpegOutput("-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy")
		seen := map[string]int{}
		for _, m := range regexp.MustCompile(`"([^"]+)"\s+\(video\)`).FindAllStringSubmatch(out, -1) {
			n := seen[m[1]]
			seen[m[1]]++
			name := m[1]
			if n > 0 {
				name = fmt.Sprintf("%s #%d", name, n+1)
			}
			cams = append(cams, Camera{name, "video=" + m[1], n})
		}
	case "linux":
		paths, _ := filepath.Glob("/dev/video*")
		sort.Strings(paths)
		for _, p := range paths {
			sys := "/sys/class/video4linux/" + filepath.Base(p)
			if idx, err := os.ReadFile(sys + "/index"); err == nil && strings.TrimSpace(string(idx)) != "0" {
				continue // metadata node
			}
			name, _ := os.ReadFile(sys + "/name")
			cams = append(cams, Camera{Name: strings.TrimSpace(string(name) + " " + filepath.Base(p)), Dev: p})
		}
	}
	return cams
}

func videoArgs(path string, from float64) []string {
	return []string{"-hide_banner", "-loglevel", "error", "-re", "-ss", fmt.Sprintf("%.3f", from), "-i", path, "-an",
		"-vf", fmt.Sprintf("fps=%d,scale='min(1280,iw)':-2", videoFPS),
		"-pix_fmt", "rgb24", "-f", "image2pipe", "-c:v", "ppm", "-"}
}

func camArgs(c Camera) []string {
	args := []string{"-hide_banner", "-loglevel", "error", "-fflags", "nobuffer"}
	if runtime.GOOS == "windows" {
		args = append(args, "-f", "dshow", "-rtbufsize", "128M", "-video_device_number", strconv.Itoa(c.Num))
	} else {
		args = append(args, "-f", "v4l2")
	}
	return append(args, "-i", c.Dev, "-an", "-vf", "scale='min(1280,iw)':-2",
		"-pix_fmt", "rgb24", "-f", "image2pipe", "-c:v", "ppm", "-")
}

// readPPM reads one self-describing "P6" frame, so no size probing is needed.
func readPPM(r *bufio.Reader) (*image.RGBA, error) {
	var magic string
	var w, h, maxv int
	if _, err := fmt.Fscan(r, &magic, &w, &h, &maxv); err != nil {
		return nil, err
	}
	if _, err := r.ReadByte(); err != nil {
		return nil, err
	}
	if magic != "P6" || w <= 0 || h <= 0 || w > 8192 || h > 8192 {
		return nil, errors.New("bad frame from ffmpeg")
	}
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	row := make([]byte, w*3)
	for y := 0; y < h; y++ {
		if _, err := io.ReadFull(r, row); err != nil {
			return nil, err
		}
		p := img.Pix[y*img.Stride:]
		for x := 0; x < w; x++ {
			p[x*4], p[x*4+1], p[x*4+2], p[x*4+3] = row[x*3], row[x*3+1], row[x*3+2], 255
		}
	}
	return img, nil
}

type tail struct{ b []byte }

func (t *tail) Write(p []byte) (int, error) {
	t.b = append(t.b, p...)
	if len(t.b) > 2000 {
		t.b = t.b[len(t.b)-2000:]
	}
	return len(p), nil
}

type Stream struct {
	cancel context.CancelFunc
	done   chan struct{}
	frames atomic.Int64
}

// startStream always keeps only the newest frame, so the pipe never backs up.
func startStream(args []string, prev *Stream, onFrame func(context.Context, *image.RGBA) error, onEnd func(error)) *Stream {
	ctx, cancel := context.WithCancel(context.Background())
	s := &Stream{cancel: cancel, done: make(chan struct{})}
	go func() {
		defer close(s.done)
		defer cancel()
		if prev != nil {
			<-prev.done // let the camera be released first
		}
		ff := findFFmpeg()
		if ff == "" {
			onEnd(errors.New("ffmpeg not found: put it next to the app or set FFMPEG_PATH"))
			return
		}
		cmd := exec.CommandContext(ctx, ff, args...)
		hideConsole(cmd)
		errBuf := &tail{}
		cmd.Stderr = errBuf
		out, err := cmd.StdoutPipe()
		if err == nil {
			err = cmd.Start()
		}
		if err != nil {
			onEnd(err)
			return
		}
		latest := make(chan *image.RGBA, 1)
		go func() {
			defer close(latest)
			br := bufio.NewReaderSize(out, 1<<20)
			for {
				img, err := readPPM(br)
				if err != nil {
					return
				}
				s.frames.Add(1)
				select {
				case <-latest:
				default:
				}
				latest <- img
			}
		}()
		var ferr error
		for img := range latest {
			if ctx.Err() == nil && ferr == nil {
				if ferr = onFrame(ctx, img); ferr != nil {
					cancel()
				}
			}
		}
		stopped := ctx.Err() != nil
		cancel()
		_ = cmd.Wait()
		switch msg := strings.TrimSpace(string(errBuf.b)); {
		case ferr != nil:
			onEnd(ferr)
		case stopped:
		case msg != "":
			onEnd(errors.New(msg[strings.LastIndex(msg, "\n")+1:]))
		default:
			onEnd(nil)
		}
	}()
	return s
}

// ───────────────────────── Image view ─────────────────────────

type View struct {
	img       *image.RGBA
	op, sharp paint.ImageOp
	sharpSize image.Point
	ver       int
	scaling   bool
	live      bool
}

func (v *View) set(img *image.RGBA) {
	v.img, v.sharpSize = img, image.Point{}
	v.ver++
	if img != nil {
		v.op = paint.NewImageOp(img)
	}
}

// layout fills the box and shows the image "contain" fitted. Still images that are shrunk
// are resampled with Catmull-Rom in the background so they stay sharp.
func (v *View) layout(gtx layout.Context, a *App, hint string) layout.Dimensions {
	box := gtx.Constraints.Max
	paint.FillShape(gtx.Ops, cStage, clip.UniformRRect(image.Rectangle{Max: box}, gtx.Dp(12)).Op(gtx.Ops))
	if v.img == nil {
		gtx.Constraints.Min = box
		return layout.Center.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
			return a.label(gtx, 15, cMuted, hint, false)
		})
	}
	s := v.img.Rect.Size()
	k := min(float32(box.X)/float32(s.X), float32(box.Y)/float32(s.Y))
	fit := image.Pt(max(1, int(float32(s.X)*k)), max(1, int(float32(s.Y)*k)))
	iop := v.op
	if !v.live && k < 0.9 {
		if v.sharpSize == fit {
			iop = v.sharp
		} else if !v.scaling {
			v.scaling = true
			src, ver := v.img, v.ver
			go func() {
				dst := image.NewRGBA(image.Rectangle{Max: fit})
				xdraw.CatmullRom.Scale(dst, dst.Rect, src, src.Rect, xdraw.Src, nil)
				a.post(func() {
					v.scaling = false
					if v.ver == ver {
						v.sharp, v.sharpSize = paint.NewImageOp(dst), fit
					}
				})
			}()
		}
	}
	defer op.Offset(box.Sub(fit).Div(2)).Push(gtx.Ops).Pop()
	defer clip.Rect{Max: fit}.Push(gtx.Ops).Pop()
	is := iop.Size()
	defer op.Affine(f32.Affine2D{}.Scale(f32.Point{}, f32.Pt(float32(fit.X)/float32(is.X), float32(fit.Y)/float32(is.Y)))).Push(gtx.Ops).Pop()
	iop.Add(gtx.Ops)
	paint.PaintOp{}.Add(gtx.Ops)
	return layout.Dimensions{Size: box}
}

// ───────────────────────── App state ─────────────────────────

const (
	modeImage = iota
	modeVideo
	modeCam
	modeFolder
)

type row struct {
	class, n int
	sum      float32
	name     string
}

type analysis struct {
	rows  []row
	total int
	ms    float64
}

func analyse(dets []Detection, names []string, ms float64) analysis {
	m := map[int]*row{}
	for _, d := range dets {
		r := m[d.Class]
		if r == nil {
			r = &row{class: d.Class, name: names[d.Class]}
			m[d.Class] = r
		}
		r.n++
		r.sum += d.Score
	}
	a := analysis{total: len(dets), ms: ms}
	for _, r := range m {
		a.rows = append(a.rows, *r)
	}
	sort.Slice(a.rows, func(i, j int) bool {
		if a.rows[i].n != a.rows[j].n {
			return a.rows[i].n > a.rows[j].n
		}
		return a.rows[i].class < a.rows[j].class
	})
	return a
}

type App struct {
	w  *app.Window
	th *material.Theme

	qmu   sync.Mutex
	queue []func()

	detMu sync.Mutex
	det   *Detector
	conf  atomic.Uint32

	mode              int
	status, modelName string
	busy              bool
	btns              map[string]*widget.Clickable
	slider            widget.Float
	applied           float32
	ana               [4]analysis
	anaList           widget.List

	img     View
	imgSrc  *image.RGBA
	imgPath string
	imgGen  int

	vid       View
	vidPath   string
	vidDur    float64
	vidPos    float64
	cam       View
	cams      []Camera
	camSel    int
	stream    *Stream
	streamGen int
	playing   bool
	fps       float64
	ms        float64

	folder    string
	files     []string
	slots     [4]View
	slotSrc   [4]*image.RGBA
	slotName  [4]string
	slotInfo  [4]string
	folderGen int

	fb Browser
}

// post runs fn on the UI goroutine; all UI state is changed only there.
func (a *App) post(fn func()) {
	a.qmu.Lock()
	a.queue = append(a.queue, fn)
	a.qmu.Unlock()
	a.w.Invalidate()
}

func (a *App) drain() {
	a.qmu.Lock()
	q := a.queue
	a.queue = nil
	a.qmu.Unlock()
	for _, fn := range q {
		fn()
	}
}

func (a *App) confidence() float32 { return math.Float32frombits(a.conf.Load()) }

type result struct {
	img   *image.RGBA
	dets  []Detection
	names []string
	ms    float64
}

func (a *App) infer(src *image.RGBA) (result, error) {
	a.detMu.Lock()
	defer a.detMu.Unlock()
	if a.det == nil {
		return result{}, errors.New("no model loaded: press Load Model and pick a YOLO11 .onnx file")
	}
	t := time.Now()
	dets, err := a.det.detect(src, a.confidence())
	if err != nil {
		return result{}, err
	}
	ms := float64(time.Since(t).Microseconds()) / 1000
	return result{annotate(src, dets, a.det.names), dets, a.det.names, ms}, nil
}

func (a *App) loadModel(path string) {
	a.stopStream()
	a.status = "Loading model…"
	go func() {
		data, err := os.ReadFile(path)
		var d *Detector
		if err == nil {
			if ort.IsInitialized() {
				d, err = newDetector(data)
			} else {
				err = errors.New("ONNX Runtime library not loaded (onnxruntime.dll / libonnxruntime.so)")
			}
		}
		if err != nil {
			a.post(func() { a.status = "Model error: " + err.Error() })
			return
		}
		a.detMu.Lock()
		old := a.det
		a.det = d
		a.detMu.Unlock()
		if old != nil {
			old.close()
		}
		a.post(func() {
			a.modelName = fmt.Sprintf("%s  •  %dx%d  •  %d classes", filepath.Base(path), d.inW, d.inH, d.nc)
			a.status = "Model loaded, ready"
			a.rerun()
		})
	}()
}

func (a *App) rerun() {
	switch a.mode {
	case modeImage:
		a.runImage()
	case modeFolder:
		a.runFolder()
	}
}

func (a *App) runImage() {
	if a.imgSrc == nil {
		return
	}
	a.imgGen++
	gen, src := a.imgGen, a.imgSrc
	a.busy, a.status = true, "Running inference…"
	go func() {
		r, err := a.infer(src)
		a.post(func() {
			if gen != a.imgGen {
				return
			}
			a.busy = false
			if err != nil {
				a.status = err.Error()
				return
			}
			a.img.set(r.img)
			a.ana[modeImage] = analyse(r.dets, r.names, r.ms)
			a.status = fmt.Sprintf("%s: %d objects in %.0f ms", filepath.Base(a.imgPath), len(r.dets), r.ms)
		})
	}()
}

func (a *App) openImage(path string) {
	a.imgGen++
	gen := a.imgGen
	a.status = "Loading image…"
	go func() {
		img, err := loadImage(path)
		a.post(func() {
			if gen != a.imgGen {
				return
			}
			if err != nil {
				a.status = err.Error()
				return
			}
			a.imgSrc, a.imgPath = img, path
			a.img.set(img)
			a.ana[modeImage] = analysis{}
			a.runImage()
		})
	}()
}

func (a *App) shuffle() {
	if len(a.files) == 0 {
		a.status = "Select a folder that contains images first"
		return
	}
	var pick []string
	for _, i := range rand.Perm(len(a.files))[:min(4, len(a.files))] {
		pick = append(pick, a.files[i])
	}
	a.folderGen++
	gen := a.folderGen
	a.busy, a.status = true, "Loading images…"
	go func() {
		var imgs [4]*image.RGBA
		var names [4]string
		for i, p := range pick {
			names[i] = filepath.Base(p)
			imgs[i], _ = loadImage(p)
		}
		a.post(func() {
			if gen != a.folderGen {
				return
			}
			a.slotSrc, a.slotName, a.ana[modeFolder] = imgs, names, analysis{}
			for i := range a.slots {
				a.slots[i].set(imgs[i])
				a.slotInfo[i] = ""
				if names[i] != "" && imgs[i] == nil {
					a.slotInfo[i] = "unreadable"
				}
			}
			a.runFolder()
		})
	}()
}

func (a *App) runFolder() {
	if a.slotSrc == [4]*image.RGBA{} {
		a.busy = false
		return
	}
	a.folderGen++
	gen, srcs := a.folderGen, a.slotSrc
	a.busy, a.status = true, "Running inference…"
	go func() {
		var all []Detection
		var names []string
		total, count := 0.0, 0
		for i, src := range srcs {
			if src == nil {
				continue
			}
			r, err := a.infer(src)
			if err != nil {
				a.post(func() {
					if gen == a.folderGen {
						a.busy, a.status = false, err.Error()
					}
				})
				return
			}
			all, names, total, count = append(all, r.dets...), r.names, total+r.ms, count+1
			a.post(func() {
				if gen == a.folderGen {
					a.slots[i].set(r.img)
					a.slotInfo[i] = fmt.Sprintf("%d objects • %.0f ms", len(r.dets), r.ms)
				}
			})
		}
		a.post(func() {
			if gen == a.folderGen {
				a.busy = false
				a.ana[modeFolder] = analyse(all, names, total)
				a.status = fmt.Sprintf("%d objects across %d images (%.0f ms)", len(all), count, total)
			}
		})
	}()
}

func (a *App) stopStream() {
	a.streamGen++
	if a.stream != nil {
		a.stream.cancel()
	}
	a.playing, a.fps = false, 0
}

func (a *App) startStream(args []string, mode int, from float64) {
	a.stopStream()
	gen, prev := a.streamGen, a.stream
	view := &a.vid
	if mode == modeCam {
		view = &a.cam
	}
	view.live = true
	var last time.Time
	var fps float64
	var s *Stream
	ready := make(chan struct{})
	s = startStream(args, prev, func(ctx context.Context, img *image.RGBA) error {
		<-ready
		r, err := a.infer(img)
		if err != nil {
			return err
		}
		now := time.Now()
		if !last.IsZero() {
			inst := 1 / now.Sub(last).Seconds()
			if fps == 0 {
				fps = inst
			}
			fps = 0.85*fps + 0.15*inst
		}
		last = now
		f, frames, ack := fps, s.frames.Load(), make(chan struct{})
		a.post(func() {
			defer close(ack)
			if gen != a.streamGen {
				return
			}
			view.set(r.img)
			a.fps, a.ms = f, r.ms
			a.ana[mode] = analyse(r.dets, r.names, r.ms)
			if mode == modeVideo {
				a.vidPos = from + float64(frames)/videoFPS
			}
		})
		select { // wait for the UI, so a minimised window cannot pile up frames
		case <-ack:
		case <-ctx.Done():
		}
		return nil
	}, func(err error) {
		a.post(func() {
			if gen != a.streamGen {
				return
			}
			a.playing = false
			switch {
			case err != nil:
				a.status = "Stream error: " + err.Error()
			case mode == modeVideo:
				a.status, a.vidPos = "Video finished", 0
			default:
				a.status = "Webcam stopped"
			}
		})
	})
	close(ready)
	a.stream, a.playing = s, true
}

func (a *App) playVideo() {
	if a.vidPath == "" {
		a.status = "Select a video first"
		return
	}
	a.startStream(videoArgs(a.vidPath, a.vidPos), modeVideo, a.vidPos)
	a.status = "Playing " + filepath.Base(a.vidPath)
}

func (a *App) startCam() {
	if len(a.cams) == 0 {
		a.status = "No camera found: connect one and press Rescan"
		return
	}
	a.camSel %= len(a.cams)
	a.startStream(camArgs(a.cams[a.camSel]), modeCam, 0)
	a.status = "Live: " + a.cams[a.camSel].Name
}

func (a *App) rescan() {
	a.stopStream()
	a.status = "Scanning cameras…"
	go func() {
		cams := scanCameras()
		a.post(func() {
			a.cams, a.camSel = cams, 0
			a.status = fmt.Sprintf("%d camera(s) found", len(cams))
			if findFFmpeg() == "" {
				a.status = "ffmpeg not found: put it next to the app or set FFMPEG_PATH"
			}
		})
	}()
}

func (a *App) save(img *image.RGBA, name string) {
	if img == nil {
		a.status = "Nothing to save yet"
		return
	}
	a.fb.open(browseSave, "Save result", []string{".png", ".jpg", ".jpeg"}, name, func(path string) {
		if ext := strings.ToLower(filepath.Ext(path)); ext != ".png" && ext != ".jpg" && ext != ".jpeg" {
			path += ".png"
		}
		go func() {
			err := saveImage(path, img)
			a.post(func() {
				if a.status = "Saved: " + path; err != nil {
					a.status = "Save failed: " + err.Error()
				}
			})
		}()
	})
}

// ───────────────────────── In-app file / folder browser ─────────────────────────

const (
	browseFile = iota
	browseDir
	browseSave
)

type entry struct {
	name  string
	isDir bool
	click widget.Clickable
}

type Browser struct {
	show       bool
	mode       int
	title, dir string
	exts       []string
	entries    []*entry
	nFiles     int
	errText    string
	overwrite  string
	list       widget.List
	path, name widget.Editor
	places     [][2]string
	done       func(string)
}

func androidDir() string { return "/storage/emulated/0/Android/data/" + app.ID + "/files" }

func (b *Browser) open(mode int, title string, exts []string, name string, done func(string)) {
	b.show, b.mode, b.title, b.exts, b.done, b.overwrite = true, mode, title, exts, done, ""
	b.name.SetText(name)
	b.places = nil
	add := func(label, path string) {
		if st, err := os.Stat(path); err == nil && st.IsDir() {
			b.places = append(b.places, [2]string{label, path})
		}
	}
	if runtime.GOOS == "android" {
		add("App folder", androidDir())
		add("Storage", "/storage/emulated/0")
		add("Download", "/storage/emulated/0/Download")
		add("Pictures", "/storage/emulated/0/Pictures")
	} else {
		if home, err := os.UserHomeDir(); err == nil {
			add("Home", home)
			for _, n := range []string{"Desktop", "Downloads", "Pictures", "Videos", "Documents"} {
				add(n, filepath.Join(home, n))
			}
		}
		if wd, err := os.Getwd(); err == nil {
			add("App folder", wd)
		}
		if runtime.GOOS == "windows" {
			for c := 'A'; c <= 'Z'; c++ {
				add(string(c)+":", string(c)+`:\`)
			}
		} else {
			add("/", "/")
		}
	}
	if b.dir == "" && len(b.places) > 0 {
		b.dir = b.places[0][1]
	}
	b.chdir(b.dir)
}

func hasExt(name string, exts []string) bool {
	e := strings.ToLower(filepath.Ext(name))
	for _, x := range exts {
		if x == e {
			return true
		}
	}
	return false
}

func (b *Browser) chdir(dir string) {
	b.dir, b.errText, b.entries, b.nFiles = filepath.Clean(dir), "", nil, 0
	b.path.SingleLine, b.path.Submit, b.name.SingleLine = true, true, true
	b.path.SetText(b.dir)
	b.list.Axis = layout.Vertical
	b.list.Position = layout.Position{}
	list, err := os.ReadDir(b.dir)
	if err != nil {
		b.errText = err.Error()
	}
	var files []*entry
	for _, e := range list {
		if strings.HasPrefix(e.Name(), ".") {
			continue
		}
		isDir := e.IsDir()
		if e.Type()&os.ModeSymlink != 0 {
			st, err := os.Stat(filepath.Join(b.dir, e.Name()))
			isDir = err == nil && st.IsDir()
		}
		if isDir {
			b.entries = append(b.entries, &entry{name: e.Name(), isDir: true})
		} else if hasExt(e.Name(), b.exts) {
			files = append(files, &entry{name: e.Name()})
		}
	}
	b.nFiles = len(files)
	b.entries = append(b.entries, files...)
}

func (b *Browser) finish(path string) {
	b.show = false
	b.done(path)
}

func (a *App) browser(gtx layout.Context) layout.Dimensions {
	b := &a.fb
	full := gtx.Constraints.Max
	// scrim swallows clicks meant for the page underneath
	gtx.Constraints.Min = full
	a.btn("fb.scrim").Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		paint.FillShape(gtx.Ops, color.NRGBA{R: 30, G: 36, B: 64, A: 120}, clip.Rect{Max: full}.Op())
		return layout.Dimensions{Size: full}
	})
	for {
		ev, ok := b.path.Update(gtx)
		if !ok {
			break
		}
		if s, ok := ev.(widget.SubmitEvent); ok {
			b.chdir(s.Text)
		}
	}
	return layout.Center.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		size := image.Pt(min(full.X-gtx.Dp(16), gtx.Dp(720)), min(full.Y-gtx.Dp(16), gtx.Dp(620)))
		gtx.Constraints = layout.Exact(size)
		return a.card(gtx, cCard, 14, func(gtx layout.Context) layout.Dimensions {
			var places []layout.Widget
			places = append(places, a.button("fb.up", "▲ Up", cViolet, func() { b.chdir(filepath.Dir(b.dir)) }))
			for _, p := range b.places {
				places = append(places, a.button("fb.p."+p[1], p[0], cSlate, func() { b.chdir(p[1]) }))
			}
			return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
				layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 18, cIndigo, b.title, true) }),
				layout.Rigid(func(gtx layout.Context) layout.Dimensions { return flow(gtx, places...) }),
				layout.Rigid(a.field(&b.path, "Folder path (press Enter)")),
				layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
					if len(b.entries) == 0 {
						msg := b.errText
						if msg == "" {
							msg = "No matching files here"
						}
						return a.label(gtx, 14, cMuted, msg, false)
					}
					return material.List(a.th, &b.list).Layout(gtx, len(b.entries), func(gtx layout.Context, i int) layout.Dimensions {
						e := b.entries[i]
						if e.click.Clicked(gtx) {
							p := filepath.Join(b.dir, e.name)
							switch {
							case e.isDir:
								defer b.chdir(p)
							case b.mode == browseFile:
								b.finish(p)
							case b.mode == browseSave:
								b.name.SetText(e.name)
							}
						}
						return material.Clickable(gtx, &e.click, func(gtx layout.Context) layout.Dimensions {
							gtx.Constraints.Min.X = gtx.Constraints.Max.X
							return layout.UniformInset(9).Layout(gtx, func(gtx layout.Context) layout.Dimensions {
								if e.isDir {
									return a.label(gtx, 15, cIndigo, "▶  "+e.name, true)
								}
								return a.label(gtx, 15, cText, "•  "+e.name, false)
							})
						})
					})
				}),
				layout.Rigid(func(gtx layout.Context) layout.Dimensions {
					if b.mode != browseSave {
						return layout.Dimensions{}
					}
					return a.field(&b.name, "File name")(gtx)
				}),
				layout.Rigid(func(gtx layout.Context) layout.Dimensions {
					var acts []layout.Widget
					switch b.mode {
					case browseDir:
						acts = append(acts, a.button("fb.use", fmt.Sprintf("Use this folder (%d files)", b.nFiles), cGreen, func() { b.finish(b.dir) }))
					case browseSave:
						label := "Save"
						p := filepath.Join(b.dir, filepath.Base(b.name.Text()))
						if b.overwrite == p {
							label = "Overwrite existing file?"
						}
						acts = append(acts, a.button("fb.save", label, cGreen, func() {
							if strings.TrimSpace(b.name.Text()) == "" {
								return
							}
							if _, err := os.Stat(p); err == nil && b.overwrite != p {
								b.overwrite = p
								return
							}
							b.finish(p)
						}))
					}
					acts = append(acts, a.button("fb.cancel", "Cancel", cRose, func() { b.show = false }))
					return flow(gtx, acts...)
				}),
			)
		})
	})
}

// ───────────────────────── UI helpers ─────────────────────────

func (a *App) btn(id string) *widget.Clickable {
	c := a.btns[id]
	if c == nil {
		c = new(widget.Clickable)
		a.btns[id] = c
	}
	return c
}

func (a *App) label(gtx layout.Context, size unit.Sp, col color.NRGBA, s string, bold bool) layout.Dimensions {
	l := material.Label(a.th, size, s)
	l.Color, l.MaxLines = col, 1
	if bold {
		l.Font.Weight = font.Bold
	}
	return l.Layout(gtx)
}

func (a *App) button(id, text string, bg color.NRGBA, onClick func()) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		c := a.btn(id)
		if c.Clicked(gtx) {
			onClick()
			gtx.Execute(op.InvalidateCmd{})
		}
		b := material.Button(a.th, c, text)
		b.Background, b.Color, b.CornerRadius, b.TextSize = bg, cWhite, 9, 14
		b.Font.Weight = font.Bold
		b.Inset = layout.Inset{Top: 10, Bottom: 10, Left: 15, Right: 15}
		return b.Layout(gtx)
	}
}

// flow lays out widgets left to right and wraps them onto new lines.
func flow(gtx layout.Context, items ...layout.Widget) layout.Dimensions {
	gap, x, y, rowH := gtx.Dp(8), 0, 0, 0
	for _, w := range items {
		c := gtx
		c.Constraints.Min = image.Point{}
		m := op.Record(gtx.Ops)
		d := w(c)
		call := m.Stop()
		if x > 0 && x+d.Size.X > gtx.Constraints.Max.X {
			x, y, rowH = 0, y+rowH+gap, 0
		}
		t := op.Offset(image.Pt(x, y)).Push(gtx.Ops)
		call.Add(gtx.Ops)
		t.Pop()
		x, rowH = x+d.Size.X+gap, max(rowH, d.Size.Y)
	}
	return layout.Dimensions{Size: image.Pt(gtx.Constraints.Max.X, y+rowH+gap)}
}

func (a *App) card(gtx layout.Context, bg color.NRGBA, pad unit.Dp, w layout.Widget) layout.Dimensions {
	return layout.Background{}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		r := image.Rectangle{Max: gtx.Constraints.Min}
		paint.FillShape(gtx.Ops, cBorder, clip.UniformRRect(r, gtx.Dp(14)).Op(gtx.Ops))
		paint.FillShape(gtx.Ops, bg, clip.UniformRRect(r.Inset(1), gtx.Dp(13)).Op(gtx.Ops))
		return layout.Dimensions{Size: r.Max}
	}, func(gtx layout.Context) layout.Dimensions {
		return layout.UniformInset(pad).Layout(gtx, w)
	})
}

func (a *App) field(ed *widget.Editor, hint string) layout.Widget {
	return func(gtx layout.Context) layout.Dimensions {
		return layout.Inset{Top: 4, Bottom: 8}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
			gtx.Constraints.Min.X = gtx.Constraints.Max.X
			return a.card(gtx, cBg, 9, material.Editor(a.th, ed, hint).Layout)
		})
	}
}

func swatch(gtx layout.Context, col color.NRGBA, w, h unit.Dp) layout.Dimensions {
	s := image.Pt(gtx.Dp(w), gtx.Dp(h))
	paint.FillShape(gtx.Ops, col, clip.UniformRRect(image.Rectangle{Max: s}, min(s.X, s.Y)/4).Op(gtx.Ops))
	return layout.Dimensions{Size: s}
}

// ───────────────────────── Page sections ─────────────────────────

func (a *App) header(gtx layout.Context) layout.Dimensions {
	narrow := gtx.Constraints.Max.X < gtx.Dp(760)
	gtx.Constraints.Min.X = gtx.Constraints.Max.X
	titles := func(gtx layout.Context) layout.Dimensions {
		return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
			layout.Rigid(func(gtx layout.Context) layout.Dimensions { // 📟 pager icon, drawn so it shows on every OS
				d := swatch(gtx, cWhite, 34, 26)
				for _, r := range [][4]unit.Dp{{4, 4, 26, 11}, {5, 18, 5, 4}, {14, 18, 5, 4}, {23, 18, 5, 4}} {
					t := op.Offset(image.Pt(gtx.Dp(r[0]), gtx.Dp(r[1]))).Push(gtx.Ops)
					swatch(gtx, cViolet, r[2], r[3])
					t.Pop()
				}
				return d
			}),
			layout.Rigid(layout.Spacer{Width: 12}.Layout),
			layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 20, cWhite, brandTitle, true) }),
					layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 13, cWhite, appTitle, false) }),
				)
			}),
		)
	}
	side := func(gtx layout.Context) layout.Dimensions {
		return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
			layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				return layout.E.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
					return a.label(gtx, 13, cWhite, a.modelName, false)
				})
			}),
			layout.Rigid(layout.Spacer{Width: 12}.Layout),
			layout.Rigid(a.button("model", "Load Model", cAmber, func() {
				a.fb.open(browseFile, "Choose a YOLO ONNX model", []string{".onnx"}, "", a.loadModel)
			})),
		)
	}
	return layout.Background{}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
		s := gtx.Constraints.Min
		defer clip.Rect{Max: s}.Push(gtx.Ops).Pop()
		paint.LinearGradientOp{Stop2: f32.Pt(float32(s.X), 0), Color1: cIndigo, Color2: cPink}.Add(gtx.Ops)
		paint.PaintOp{}.Add(gtx.Ops)
		return layout.Dimensions{Size: s}
	}, func(gtx layout.Context) layout.Dimensions {
		return layout.UniformInset(12).Layout(gtx, func(gtx layout.Context) layout.Dimensions {
			if narrow {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx, layout.Rigid(titles), layout.Rigid(layout.Spacer{Height: 8}.Layout), layout.Rigid(side))
			}
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx, layout.Flexed(1, titles), layout.Flexed(1, side))
		})
	})
}

func (a *App) controls(gtx layout.Context) layout.Dimensions {
	names := []string{"Image", "Video", "Webcam", "Folder"}
	colors := []color.NRGBA{cIndigo, cRose, cGreen, cAmber}
	var tabs []layout.Widget
	for i, n := range names {
		bg := rgb(0xA5ADC8)
		if i == a.mode {
			bg = colors[i]
		}
		tabs = append(tabs, a.button("tab."+n, n, bg, func() {
			if a.mode != i {
				a.stopStream()
				a.mode = i
				if i == modeCam && a.cams == nil && runtime.GOOS != "android" {
					a.rescan()
				}
				a.rerun()
			}
		}))
	}
	if a.slider.Update(gtx) || a.slider.Dragging() {
		c := float32(math.Round(float64(0.1+a.slider.Value*0.8)*20) / 20)
		a.conf.Store(math.Float32bits(c))
		a.slider.Value = (c - 0.1) / 0.8
	}
	if c := a.confidence(); !a.slider.Dragging() && c != a.applied {
		a.applied = c
		a.rerun()
	}
	conf := func(gtx layout.Context) layout.Dimensions {
		gtx.Constraints.Max.X = min(gtx.Constraints.Max.X, gtx.Dp(400))
		return a.card(gtx, cCard, 7, func(gtx layout.Context) layout.Dimensions {
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
				layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 14, cText, "Confidence", true) }),
				layout.Flexed(1, material.Slider(a.th, &a.slider).Layout),
				layout.Rigid(func(gtx layout.Context) layout.Dimensions {
					return a.label(gtx, 16, cIndigo, fmt.Sprintf("%.2f", a.confidence()), true)
				}),
			)
		})
	}
	return flow(gtx, append(tabs, conf)...)
}

func (a *App) toolbar(gtx layout.Context) layout.Dimensions {
	desktop := runtime.GOOS != "android"
	var items []layout.Widget
	add := func(id, text string, col color.NRGBA, fn func()) {
		items = append(items, a.button(id, text, col, fn))
	}
	info := ""
	switch a.mode {
	case modeImage:
		add("i.sel", "Select Image", cIndigo, func() { a.fb.open(browseFile, "Select an image", imageExts, "", a.openImage) })
		add("i.run", "Re-run", cSky, a.runImage)
		add("i.save", "Save Result", cGreen, func() {
			var out *image.RGBA
			if a.imgSrc != nil && a.img.img != a.imgSrc && !a.busy {
				out = a.img.img
			}
			a.save(out, strings.TrimSuffix(filepath.Base(a.imgPath), filepath.Ext(a.imgPath))+"_result.png")
		})
		add("i.clear", "Clear", cRose, func() {
			a.imgGen++
			a.imgSrc, a.imgPath, a.busy, a.ana[modeImage] = nil, "", false, analysis{}
			a.img.set(nil)
			a.status = "Cleared"
		})
		if a.imgSrc != nil {
			info = fmt.Sprintf("%s  •  %d x %d px", filepath.Base(a.imgPath), a.imgSrc.Rect.Dx(), a.imgSrc.Rect.Dy())
		}
	case modeVideo:
		if !desktop {
			break
		}
		add("v.sel", "Select Video", cIndigo, func() {
			a.stopStream()
			a.fb.open(browseFile, "Select a video", videoExts, "", func(p string) {
				a.vidPath, a.vidPos, a.vidDur, a.ana[modeVideo] = p, 0, 0, analysis{}
				go func() {
					d := probeDuration(p)
					a.post(func() {
						if a.vidPath == p {
							a.vidDur = d
						}
					})
				}()
				a.playVideo()
			})
		})
		play := "Play"
		if a.playing {
			play = "Pause"
		}
		add("v.play", play, cGreen, func() {
			if a.playing {
				a.stopStream() // position is kept, Play resumes from it
				a.status = "Paused"
			} else {
				a.playVideo()
			}
		})
		add("v.stop", "Stop", cAmber, func() { a.stopStream(); a.vidPos = 0; a.status = "Stopped" })
		add("v.save", "Save Frame", cSky, func() { a.save(a.vid.img, "video_frame.png") })
		add("v.clear", "Clear", cRose, func() {
			a.stopStream()
			a.vidPath, a.vidPos, a.vidDur, a.ana[modeVideo] = "", 0, 0, analysis{}
			a.vid.set(nil)
			a.status = "Cleared"
		})
		if a.vidPath != "" {
			info = fmt.Sprintf("%s  •  %.1f / %.1f s", filepath.Base(a.vidPath), a.vidPos, a.vidDur)
		}
	case modeCam:
		if !desktop {
			break
		}
		add("c.start", "Start Webcam", cGreen, a.startCam)
		add("c.swap", "Swap Cam", cIndigo, func() {
			if len(a.cams) < 2 {
				a.status = "Only one camera available"
				return
			}
			a.camSel = (a.camSel + 1) % len(a.cams)
			if a.playing {
				a.startCam()
			}
		})
		add("c.stop", "Stop", cAmber, func() { a.stopStream(); a.status = "Webcam stopped" })
		add("c.cap", "Capture", cSky, func() { a.save(a.cam.img, "capture_"+time.Now().Format("20060102_150405")+".png") })
		add("c.scan", "Rescan", cViolet, a.rescan)
		add("c.clear", "Clear", cRose, func() {
			a.stopStream()
			a.cam.set(nil)
			a.ana[modeCam] = analysis{}
			a.status = "Cleared"
		})
		info = "No camera detected"
		if len(a.cams) > 0 {
			info = fmt.Sprintf("Camera %d of %d: %s", a.camSel+1, len(a.cams), a.cams[a.camSel%len(a.cams)].Name)
		}
	case modeFolder:
		add("f.sel", "Select Folder", cIndigo, func() {
			a.fb.open(browseDir, "Select an image folder", imageExts, "", func(dir string) {
				list, err := os.ReadDir(dir)
				if err != nil {
					a.status = err.Error()
					return
				}
				a.folder, a.files = dir, nil
				for _, e := range list {
					if !e.IsDir() && hasExt(e.Name(), imageExts) {
						a.files = append(a.files, filepath.Join(dir, e.Name()))
					}
				}
				a.shuffle()
			})
		})
		add("f.shuffle", "Shuffle 4 Images", cGreen, a.shuffle)
		add("f.save", "Save Result", cSky, func() {
			if a.busy || a.slotSrc == [4]*image.RGBA{} {
				a.status = "Nothing to save yet"
				return
			}
			var imgs [4]*image.RGBA
			for i := range imgs {
				imgs[i] = a.slots[i].img
			}
			names := a.slotName
			a.fb.open(browseDir, "Choose where to save the results", imageExts, "", func(dir string) {
				go func() {
					n := 0
					var last error
					for i, img := range imgs {
						if img == nil {
							continue
						}
						// keep the extension in the name so a.jpg and a.png do not collide
						p := filepath.Join(dir, strings.ReplaceAll(names[i], ".", "_")+"_result.png")
						if err := saveImage(p, img); err != nil {
							last = err
						} else {
							n++
						}
					}
					a.post(func() {
						if a.status = fmt.Sprintf("Saved %d result images to %s", n, dir); last != nil {
							a.status = "Save failed: " + last.Error()
						}
					})
				}()
			})
		})
		add("f.clear", "Clear", cRose, func() {
			a.folderGen++
			a.slotSrc, a.slotName, a.slotInfo, a.busy = [4]*image.RGBA{}, [4]string{}, [4]string{}, false
			for i := range a.slots {
				a.slots[i].set(nil)
			}
			a.ana[modeFolder] = analysis{}
			a.status = "Cleared"
		})
		if a.folder != "" {
			info = fmt.Sprintf("%s  •  %d images", a.folder, len(a.files))
		}
	}
	return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return flow(gtx, items...) }),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 13, cMuted, info, false) }),
	)
}

func (a *App) stage(gtx layout.Context) layout.Dimensions {
	if runtime.GOOS == "android" && (a.mode == modeVideo || a.mode == modeCam) {
		return layout.Center.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
			return a.label(gtx, 15, cMuted, "Desktop only. On Android use Image or Folder.", false)
		})
	}
	switch a.mode {
	case modeImage:
		return a.img.layout(gtx, a, "Select an image to run detection")
	case modeFolder:
		cell := func(i int) layout.FlexChild {
			return layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				gtx.Constraints.Min = gtx.Constraints.Max
				return layout.UniformInset(3).Layout(gtx, func(gtx layout.Context) layout.Dimensions {
					return a.card(gtx, cCard, 6, func(gtx layout.Context) layout.Dimensions {
						name := a.slotName[i]
						if name == "" {
							name = fmt.Sprintf("Slot %d", i+1)
						}
						return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
							layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 13, cText, name, true) }),
							layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 11, cMuted, a.slotInfo[i], false) }),
							layout.Flexed(1, func(gtx layout.Context) layout.Dimensions { return a.slots[i].layout(gtx, a, "Empty") }),
						)
					})
				})
			})
		}
		line := func(i int) layout.FlexChild {
			return layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{}.Layout(gtx, cell(i), cell(i+1))
			})
		}
		return layout.Flex{Axis: layout.Vertical}.Layout(gtx, line(0), line(2))
	}
	view, hint := &a.vid, "Select a video to start"
	if a.mode == modeCam {
		view, hint = &a.cam, "Press Start Webcam for live detection"
	}
	dims := view.layout(gtx, a, hint)
	if view.img != nil { // FPS overlay
		t := op.Offset(image.Pt(gtx.Dp(10), gtx.Dp(10))).Push(gtx.Ops)
		c := gtx
		c.Constraints.Min = image.Point{}
		a.card(c, cCard, 8, func(gtx layout.Context) layout.Dimensions {
			return a.label(gtx, 16, cGreen, fmt.Sprintf("FPS %.1f  |  %.0f ms", a.fps, a.ms), true)
		})
		t.Pop()
	}
	return dims
}

func (a *App) results(gtx layout.Context) layout.Dimensions {
	gtx.Constraints.Min = gtx.Constraints.Max
	r := a.ana[a.mode]
	columns := func(gtx layout.Context, col color.NRGBA, c color.NRGBA, name, n, avg string, bold bool) layout.Dimensions {
		cell := func(s string) layout.FlexChild {
			return layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				gtx.Constraints.Min.X = gtx.Dp(52)
				gtx.Constraints.Max.X = gtx.Dp(52)
				return a.label(gtx, 14, c, s, bold)
			})
		}
		return layout.Inset{Top: 5, Bottom: 5}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
			return layout.Flex{Alignment: layout.Middle}.Layout(gtx,
				layout.Rigid(func(gtx layout.Context) layout.Dimensions { return swatch(gtx, col, 12, 12) }),
				layout.Rigid(layout.Spacer{Width: 8}.Layout),
				layout.Flexed(1, func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 14, c, name, bold) }),
				cell(n), cell(avg),
			)
		})
	}
	return a.card(gtx, cCard, 12, func(gtx layout.Context) layout.Dimensions {
		summary := "No detections yet"
		if r.ms > 0 {
			summary = fmt.Sprintf("%d objects  •  %d classes  •  %.0f ms", r.total, len(r.rows), r.ms)
		}
		return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
			layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 17, cIndigo, "Results Analysis", true) }),
			layout.Rigid(func(gtx layout.Context) layout.Dimensions { return a.label(gtx, 13, cMuted, summary, false) }),
			layout.Rigid(func(gtx layout.Context) layout.Dimensions {
				return columns(gtx, cCard, cMuted, "Class", "Count", "Conf", true)
			}),
			layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
				return material.List(a.th, &a.anaList).Layout(gtx, len(r.rows), func(gtx layout.Context, i int) layout.Dimensions {
					x := r.rows[i]
					return columns(gtx, classColor(x.class), cText, x.name, strconv.Itoa(x.n), fmt.Sprintf("%.2f", x.sum/float32(x.n)), false)
				})
			}),
		)
	})
}

func (a *App) layout(gtx layout.Context) {
	paint.Fill(gtx.Ops, cBg)
	page := gtx
	if a.fb.show {
		page = gtx.Disabled()
	}
	narrow := gtx.Constraints.Max.X < gtx.Dp(820)
	layout.Flex{Axis: layout.Vertical}.Layout(page,
		layout.Rigid(a.header),
		layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
			return layout.UniformInset(10).Layout(gtx, func(gtx layout.Context) layout.Dimensions {
				return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
					layout.Rigid(a.controls),
					layout.Rigid(a.toolbar),
					layout.Rigid(layout.Spacer{Height: 6}.Layout),
					layout.Flexed(1, func(gtx layout.Context) layout.Dimensions {
						if narrow {
							return layout.Flex{Axis: layout.Vertical}.Layout(gtx,
								layout.Flexed(0.66, a.stage),
								layout.Rigid(layout.Spacer{Height: 8}.Layout),
								layout.Flexed(0.34, a.results))
						}
						return layout.Flex{}.Layout(gtx,
							layout.Flexed(1, a.stage),
							layout.Rigid(layout.Spacer{Width: 10}.Layout),
							layout.Rigid(func(gtx layout.Context) layout.Dimensions {
								gtx.Constraints = layout.Exact(image.Pt(gtx.Dp(320), gtx.Constraints.Max.Y))
								return a.results(gtx)
							}))
					}),
				)
			})
		}),
		layout.Rigid(func(gtx layout.Context) layout.Dimensions {
			return layout.Inset{Left: 14, Right: 14, Bottom: 7}.Layout(gtx, func(gtx layout.Context) layout.Dimensions {
				col, s := cMuted, a.status
				if a.busy {
					col, s = cAmber, "● "+s
				}
				return a.label(gtx, 13, col, s, false)
			})
		}),
	)
	if a.fb.show {
		a.browser(gtx)
	}
}

// autoStart loads ONNX Runtime and the first model it can find.
func (a *App) autoStart() {
	if runtime.GOOS == "android" {
		_ = os.MkdirAll(androidDir(), 0o755)
	}
	ort.SetSharedLibraryPath(findORTLib())
	if err := ort.InitializeEnvironment(); err != nil {
		a.status = "ONNX Runtime failed to load: " + err.Error()
		return
	}
	dirs := appDirs()
	if runtime.GOOS == "android" {
		dirs = []string{androidDir()}
	}
	var cands []string
	if p := os.Getenv("YOLO_MODEL"); p != "" {
		cands = append(cands, p)
	}
	for _, d := range dirs {
		cands = append(cands, filepath.Join(d, "yolo11n.onnx"), filepath.Join(d, "models", "yolo11n.onnx"))
	}
	for _, p := range cands {
		if _, err := os.Stat(p); err == nil {
			a.loadModel(p)
			return
		}
	}
	a.status = "No model found: press Load Model and choose yolo11n.onnx"
}

func (a *App) run() error {
	var ops op.Ops
	maximized := false
	for {
		switch e := a.w.Event().(type) {
		case app.DestroyEvent:
			if a.stream != nil { // make sure ffmpeg is gone before exit
				a.stream.cancel()
				select {
				case <-a.stream.done:
				case <-time.After(2 * time.Second):
				}
			}
			return e.Err
		case app.FrameEvent:
			gtx := app.NewContext(&ops, e)
			a.drain()
			a.layout(gtx)
			e.Frame(gtx.Ops)
			if !maximized && runtime.GOOS != "android" {
				maximized = true
				a.w.Option(app.Maximized.Option())
			}
		}
	}
}

func main() {
	a := &App{w: new(app.Window), th: material.NewTheme(), btns: map[string]*widget.Clickable{}, modelName: "Model: not loaded"}
	a.th.Shaper = text.NewShaper(text.WithCollection(gofont.Collection()))
	a.th.Palette = material.Palette{Bg: cBg, Fg: cText, ContrastBg: cIndigo, ContrastFg: cWhite}
	a.conf.Store(math.Float32bits(0.3))
	a.applied, a.slider.Value = 0.3, 0.25
	a.anaList.Axis = layout.Vertical
	a.w.Option(app.Title("📟 "+appTitle), app.Size(1280, 820), app.MinSize(420, 560))
	go func() {
		a.post(a.autoStart)
		if err := a.run(); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}()
	app.Main()
}
