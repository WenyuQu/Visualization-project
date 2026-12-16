(() => {
  const canvas = document.querySelector('#cloud');
  const gl = canvas.getContext('webgl', {alpha:false, antialias:false});
  if (!gl || !window.ulmCloud) return;
  const program = gl.createProgram();
  function shader(type, source) {
    const item = gl.createShader(type);
    gl.shaderSource(item, source);
    gl.compileShader(item);
    if (!gl.getShaderParameter(item, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(item));
    gl.attachShader(program, item);
  }
  shader(gl.VERTEX_SHADER, `
    attribute vec3 position;
    attribute vec2 track;
    uniform vec4 view;
    uniform vec4 layout;
    varying vec3 tint;
    void main() {
      vec3 p = position * 1.09223;
      p.y = -p.y;
      float a = view.x, b = view.y;
      p.xz = mat2(cos(a), sin(a), -sin(a), cos(a)) * p.xz;
      p.yz = mat2(cos(b), sin(b), -sin(b), cos(b)) * p.yz;
      float perspective = 1.0 / (1.0 - p.z * 0.45);
      gl_Position = vec4(p.xy * layout.xy * perspective + layout.zw, 0., 1.);
      float pulse = smoothstep(.83,1.,cos(6.28318*(track.y-view.z)));
      gl_PointSize = (1.75 + pulse * 1.7) * view.w * perspective;
      tint = mix(vec3(.045,.46,1.),vec3(1.,.56,.09),track.x)
        * (.13 + .62*pulse) * perspective;
    }`);
  shader(gl.FRAGMENT_SHADER, `
    precision mediump float;
    varying vec3 tint;
    void main() {
      vec2 d = gl_PointCoord * 2. - 1.;
      gl_FragColor = vec4(tint * exp(-3. * dot(d,d)),1.);
    }`);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return;
  const data = Uint8Array.from(atob(window.ulmCloud), c => c.charCodeAt(0));
  delete window.ulmCloud;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  function attribute(name, size, type, offset) {
    const index = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, size, type, true, 8, offset);
  }
  attribute('position',3,gl.SHORT,0);
  attribute('track',2,gl.UNSIGNED_BYTE,6);
  const view = gl.getUniformLocation(program,'view');
  const layout = gl.getUniformLocation(program,'layout');
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE);
  gl.clearColor(.024,.035,.067,1);
  const explore = document.querySelector('#explore-cloud');
  const tools = document.querySelector('#cloud-tools');
  const caption = document.querySelector('#scene-caption');
  const pointers = new Map();
  let yaw = .32, pitch = -.3, zoom = 1, elapsed = 0, previous = 0;
  let active = false, paused = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let visible = true, hover = 0, target = 0;
  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const ratio = Math.min(devicePixelRatio, 1.5);
    const mobile = width <= 850 && !active;
    const scale = Math.min(width * (active ? 1.45 : mobile ? 1.5 : .84),
                           height * (active ? 1.45 : mobile ? .52 : 1.25)) * zoom;
    if (canvas.width !== Math.round(width*ratio) || canvas.height !== Math.round(height*ratio)) {
      canvas.width = Math.round(width*ratio);
      canvas.height = Math.round(height*ratio);
      gl.viewport(0,0,canvas.width,canvas.height);
    }
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform4f(layout,scale/width,scale/height,active || mobile ? 0 : .39,
      active ? .06 : mobile ? .39 : 0);
    gl.uniform4f(view,yaw+hover,pitch,elapsed*.32,ratio*Math.min(1.6,scale/1150+.22));
    gl.drawArrays(gl.POINTS,0,data.length/8);
  }
  function frame(now) {
    const dt = Math.min((now-previous)/1000,.06);
    previous = now;
    if (visible && !paused && !dialog.open && dt > 0) {
      elapsed += dt;
      if (!active) yaw += dt*.09;
      hover += (target-hover)*.08;
      draw();
    }
    requestAnimationFrame(frame);
  }
  function setExplore(value) {
    active = value;
    document.body.classList.toggle('exploring',value);
    tools.hidden = !value;
    pointers.clear();
    zoom = 1;
    hover = target = 0;
    if (!value) { yaw=.32; pitch=-.3; }
    draw();
    (value ? document.querySelector('#exit-view') : explore).focus({preventScroll:true});
  }
  function magnify(factor) {
    zoom = Math.max(.5, Math.min(6, zoom*factor));
    draw();
  }
  const distance = () => {
    const [a,b] = pointers.values();
    return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
  };
  canvas.onpointerdown = event => {
    if (!active) return;
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId,event);
  };
  canvas.onpointermove = event => {
    const last = pointers.get(event.pointerId);
    if (!last) return;
    const span = pointers.size===2 ? distance() : 0;
    pointers.set(event.pointerId,event);
    if (span) magnify(distance()/span);
    else {
      yaw -= (event.clientX-last.clientX)*.008;
      pitch += (event.clientY-last.clientY)*.008;
      draw();
    }
  };
  canvas.onlostpointercapture = event => pointers.delete(event.pointerId);
  canvas.addEventListener('wheel', event => {
    if (!active) return;
    event.preventDefault();
    magnify(Math.exp(-event.deltaY*.001));
  },{passive:false});
  document.querySelector('#demo').onpointermove = event => {
    if (!active && event.pointerType==='mouse') target = (event.clientX/innerWidth-.5)*.36;
  };
  explore.onclick = () => setExplore(true);
  document.querySelector('#exit-view').onclick = () => setExplore(false);
  document.querySelector('#reset-view').onclick = () => {
    yaw=.32; pitch=-.3; zoom=1; draw();
  };
  document.addEventListener('keydown', event => {
    if (active && event.key==='Escape') setExplore(false);
  });
  const control = toggle.cloneNode();
  toggle.replaceWith(control);
  control.setAttribute('aria-controls','cloud');
  const update = () => { control.textContent = paused ? 'Play' : 'Pause'; };
  control.onclick = () => { paused=!paused; update(); };
  update();
  backdrop.pause();
  backdrop.hidden = true;
  backdrop.style.display = 'none';
  canvas.hidden = explore.hidden = false;
  caption.textContent = '3D rat-brain tracks · Colour shows depth direction · Simulated motion';
  new IntersectionObserver(([entry]) => { visible=entry.isIntersecting; }).observe(canvas);
  window.addEventListener('resize',draw);
  canvas.onwebglcontextlost = () => {
    if (active) setExplore(false);
    canvas.hidden = explore.hidden = true;
    visible = false;
    backdrop.hidden = false;
    backdrop.style.display = '';
    control.replaceWith(toggle);
    caption.textContent = 'Vessel focus · Simulated playback · 15 s';
    if (!paused) backdrop.play().catch(updatePlayback);
  };
  draw();
  requestAnimationFrame(frame);
})();
