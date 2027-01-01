"use strict";
// Analytic spheres and capped cylinders. All lengths are in projected CSS pixels.
// Depth is solved per fragment, so a rotating bond can cross another bond or atom
// without the whole stick jumping in front. One WebGL context serves both cameras.
// biome-ignore lint/correctness/noUnusedVariables: classic script called by molecularScene
function molecularDepth() {
  const vertex =
    "#version 300 es\n" +
    [
      "layout(location=0) in vec3 start;",
      "layout(location=1) in vec3 endPoint;",
      "layout(location=2) in vec3 ca;",
      "layout(location=3) in vec3 cb;",
      "layout(location=4) in vec3 params;",
      "flat out vec3 a,b,c,d,info; out vec2 screen; uniform vec2 viewport;",
      "void main(){",
      "  a=start; b=endPoint; c=ca; d=cb; info=params;",
      "  vec2 extent=vec2(params.x+1.0);",
      "  vec2 s=vec2(gl_VertexID&1,(gl_VertexID>>1)&1);",
      "  screen=mix(min(a.xy,b.xy)-extent,max(a.xy,b.xy)+extent,s);",
      "  gl_Position=vec4((screen/viewport*2.0-1.0)*vec2(1,-1),0,1);",
      "}",
    ].join("\n");
  const fragment =
    "#version 300 es\n" +
    [
      "precision highp float;",
      "flat in vec3 a,b,c,d,info; in vec2 screen;",
      "uniform float depthScale; out vec4 outColor;",
      "void main(){",
      "  float r=info.x; vec3 axis=b-a; float len=length(axis);",
      "  vec2 delta=screen-a.xy; vec3 n; float z; vec3 color=c; float ao=1.;",
      "  if(len<0.0001){",
      "    float t=r*r-dot(delta,delta); if(t<0.)discard;",
      "    n=vec3(delta,sqrt(t))/r; z=a.z+r*n.z;",
      "  }else{",
      "    vec3 u=axis/len; float h=dot(u.xy,u.xy); if(h<0.000001)discard;",
      "    float along=dot(delta,u.xy)/h;",
      "    vec2 lateral=delta-u.xy*along;",
      "    float q=r*r-dot(lateral,lateral); if(q<0.)discard;",
      "    float dz=sqrt(q/h); float t=along+u.z*dz;",
      "    if(t<0.||t>len)discard;",
      "    if(info.y>0. && fract(t/info.y)>0.60)discard;",
      "    z=a.z+along*u.z+dz;",
      "    n=normalize(vec3(delta, z-a.z)-t*u);",
      "    color=mix(c,d,smoothstep(-0.55,0.55,t-len*.5));",
      "    float edge=min(t,len-t)/len;",
      "    ao=.61+.39*smoothstep(.1,.42,edge);",
      "  }",
      "  gl_FragDepth=clamp(.5-z*depthScale,0.,1.);",
      "  vec3 light=normalize(vec3(-.57,-.86,1.05));",
      "  float diffuse=max(0.,dot(light,n));",
      "  float shine=max(0.,dot(normalize(light+vec3(0,0,1)),n));",
      "  float edge=1.-max(0.,n.z);",
      "  vec3 rgb=color*(.49+.58*diffuse)+vec3(.03,.045,.076)*max(n.y,0.);",
      "  rgb+=(.32*pow(shine,65.)+.12*pow(shine,8.))*vec3(.92,.98,1.);",
      "  rgb+=vec3(.13,.18,.24)*pow(edge,2.5);",
      "  rgb+=vec3(.09,.095,.1)*max(dot(n,normalize(vec3(.9,-.1,.3))),0.);",
      "  outColor=vec4(rgb*ao,1.);",
      "}",
    ].join("\n");
  let init,
    disabled = false;
  function setup() {
    const surface = document.createElement("canvas");
    const gl = surface.getContext("webgl2", {
      alpha: true,
      antialias: false,
      depth: true,
      premultipliedAlpha: true,
    });
    if (!gl) return null;
    const program = gl.createProgram();
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    for (let k = 0; k < 5; k++) {
      gl.enableVertexAttribArray(k);
      gl.vertexAttribPointer(k, 3, gl.FLOAT, false, 60, 12 * k);
      gl.vertexAttribDivisor(k, 1);
    }
    return {
      surface,
      gl,
      viewport: gl.getUniformLocation(program, "viewport"),
      depth: gl.getUniformLocation(program, "depthScale"),
    };
  }
  return (ctx, w, h, scale, items) => {
    if (disabled || typeof document === "undefined" || !document.createElement) return false;
    try {
      init ||= setup();
      if (!init || init.gl.isContextLost()) {
        disabled = true;
        return false;
      }
      const { surface, gl, viewport, depth } = init;
      const width = Math.round(w * scale),
        height = Math.round(h * scale);
      if (surface.width !== width) surface.width = width;
      if (surface.height !== height) surface.height = height;
      if (gl.drawingBufferWidth !== width || gl.drawingBufferHeight !== height) return false;
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform2f(viewport, w, h);
      let extent = 1;
      for (let i = 0; i < items.length; i += 15)
        extent = Math.max(
          extent,
          Math.abs(items[i + 2]) + items[i + 12],
          Math.abs(items[i + 5]) + items[i + 12],
        );
      gl.uniform1f(depth, 0.49 / extent);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(items), gl.STREAM_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, items.length / 15);
      if (gl.getError() !== gl.NO_ERROR) {
        disabled = true;
        return false;
      }
      ctx.drawImage(surface, 0, 0, w, h);
      return true;
    } catch {
      disabled = true;
      return false;
    }
  };
}
