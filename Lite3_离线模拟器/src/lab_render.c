/* Offline RGB-D renderer. Coordinates in metres: right, forward, up.
   Build for Windows x64: cl /O2 /LD /MD lab_render.c /link /OUT:lab_render.dll */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

typedef struct {float x,y,z;} V;
static V v(float x,float y,float z){V a={x,y,z};return a;}
static V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
static V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
static V mul(V a,float t){return v(a.x*t,a.y*t,a.z*t);}
static float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V unit(V a){return mul(a,1.f/sqrtf(dot(a,a)+1e-14f));}
static float clamp(float a,float lo,float hi){return fminf(hi,fmaxf(lo,a));}
static float fract(float a){return a-floorf(a);}
static V blend(V a,V b,float t){return add(mul(a,1-t),mul(b,t));}
static V low(V a,V b){return v(fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z));}
static V high(V a,V b){return v(fmaxf(a.x,b.x),fmaxf(a.y,b.y),fmaxf(a.z,b.z));}
static float axis(V a,int i){return i==0?a.x:i==1?a.y:a.z;}

enum { FLOOR,WALL,TRIM,DOOR,CHROME,SEAT,RUBBER,STEEL,HOUSING,STRIPE,LENS,LED,CRATE,
       FRAME,FLUOR,PEG,CABLE,TOP,WHITE,PARCEL,CONE_ORANGE,BLOCK_RED,BLOCK_GREEN,
       BANNER,RAIL,HOOD,PANEL,UPRIGHT,FELT,MONITOR,ENCLOSURE,GAUGE_BOARD };
enum { BOX, OVAL, TUBE, FRUSTUM };
typedef struct {V a,b,lo,hi,dir;float length,rad;int type,mat,owner;} Shape;
typedef struct {V lo,hi;int start,count,left,right;} Node;
typedef struct {V position,colour;float power;} Lamp;
typedef struct {float visible,x,y,z,w,h;} Prop;
typedef struct Scene {Shape s[512];Node n[1024];int ids[512],count,nodes,owner;
                float target,lateral,height,width,heading_cos,heading_sin;
                V robot_origin;struct Scene *robot,*venue;
                Lamp lamps[3];int external,quality;
                const Prop *props;
                const uint8_t *board;const float *plates;int board_w,board_h,contest;} Scene;
typedef struct {float t;int mat;V normal;int owner;} Hit;
typedef struct {V o,d,inv;} Ray;
static Ray ray(V o,V d){Ray r={o,d,{1.f/(fabsf(d.x)<1e-12f?1e-12f:d.x),
                                     1.f/(fabsf(d.y)<1e-12f?1e-12f:d.y),
                                     1.f/(fabsf(d.z)<1e-12f?1e-12f:d.z)}};return r;}
static void shape(Scene *s,int type,V a,V b,float radius,int mat){
    if(s->count>=512)return;
    Shape *p=&s->s[s->count];p->type=type;p->a=a;p->b=b;p->mat=mat;p->owner=s->owner;p->rad=radius;
    if(type==OVAL){p->lo=sub(a,b);p->hi=add(a,b);}
    else {
        V pad=v(radius,radius,radius);
        p->lo=sub(low(a,b),pad);p->hi=add(high(a,b),pad);
        if(type==TUBE){V delta=sub(b,a);p->length=sqrtf(dot(delta,delta));p->dir=unit(delta);}
    }
    s->ids[s->count]=s->count;s->count++;
}
static void box(Scene*s,V a,V b,int m){shape(s,BOX,a,b,0,m);}
static void oval(Scene*s,V c,V radii,int m){shape(s,OVAL,c,radii,0,m);}
static void tube(Scene*s,V a,V b,float r,int m){shape(s,TUBE,a,b,r,m);}

static int build(Scene *s,int start,int count){
    int at=s->nodes++,i,mid=start;
    Node *n=&s->n[at];n->start=start;n->count=count;
    n->lo=v(1e5f,1e5f,1e5f);n->hi=mul(n->lo,-1);
    for(i=start;i<start+count;i++){Shape*p=&s->s[s->ids[i]];n->lo=low(n->lo,p->lo);n->hi=high(n->hi,p->hi);}
    if(count<=3)return at;
    V d=sub(n->hi,n->lo);int ax=d.x>d.y?0:1;if(d.z>axis(d,ax))ax=2;
    float pivot=axis(add(n->lo,n->hi),ax);
    for(i=start;i<start+count;i++){
        Shape*p=&s->s[s->ids[i]];
        if(axis(add(p->lo,p->hi),ax)<pivot){int t=s->ids[mid];s->ids[mid++]=s->ids[i];s->ids[i]=t;}
    }
    if(mid==start||mid==start+count)mid=start+count/2;
    n->count=0;n->left=build(s,start,mid-start);n->right=build(s,mid,start+count-mid);return at;
}
static __forceinline float slab(Ray r,V lo,V hi,float limit,float *exit_t){
    float ax=(lo.x-r.o.x)*r.inv.x, bx=(hi.x-r.o.x)*r.inv.x;
    float ay=(lo.y-r.o.y)*r.inv.y, by=(hi.y-r.o.y)*r.inv.y;
    float az=(lo.z-r.o.z)*r.inv.z, bz=(hi.z-r.o.z)*r.inv.z;
    float near_x=ax<bx?ax:bx, near_y=ay<by?ay:by, near_z=az<bz?az:bz;
    float far_x=ax>bx?ax:bx, far_y=ay>by?ay:by, far_z=az>bz?az:bz;
    float t=near_x>near_y?near_x:near_y;
    t=t>near_z?t:near_z;
    float end=far_x<far_y?far_x:far_y;
    *exit_t=end<far_z?end:far_z;
    return *exit_t<.0001f || *exit_t<t || t>=limit ? 1e8f:t;
}
static int intersect(Shape *p,Ray r,Hit *out){
    float t=1e8f;V normal=v(0,0,1);
    if(p->type==BOX){
        float end;t=slab(r,p->lo,p->hi,out->t,&end);if(t==1e8f)return 0;
        if(t<.0001f)t=end;
        V q=add(r.o,mul(r.d,t)),a=sub(q,p->lo),b=sub(p->hi,q),ds=low(a,b);
        if(ds.x<=ds.y&&ds.x<=ds.z)normal=v(a.x<b.x?-1.f:1.f,0,0);
        else if(ds.y<=ds.z)normal=v(0,a.y<b.y?-1.f:1.f,0);
        else normal=v(0,0,a.z<b.z?-1.f:1.f);
    } else if(p->type==OVAL){
        V q=sub(r.o,p->a),sz=p->b;
        V a=v(q.x/sz.x,q.y/sz.y,q.z/sz.z),d=v(r.d.x/sz.x,r.d.y/sz.y,r.d.z/sz.z);
        float aa=dot(d,d),bb=dot(a,d),det=bb*bb-aa*(dot(a,a)-1);
        if(det<0)return 0;
        t=(-bb-sqrtf(det))/aa;if(t<.0001f)t=(-bb+sqrtf(det))/aa;
        if(t>=out->t || t<=.0001f)return 0;
        q=add(q,mul(r.d,t));
        normal=unit(v(q.x/(sz.x*sz.x),q.y/(sz.y*sz.y),q.z/(sz.z*sz.z)));
    } else if(p->type==FRUSTUM){
        // Smooth traffic cone, with a nonzero radius at its top.
        V q=sub(r.o,p->a),d=r.d;
        float height=p->b.z-p->a.z,top=.012f,slope=(p->rad-top)/height;
        float radius=p->rad-slope*q.z,delta=slope*d.z;
        float a=d.x*d.x+d.y*d.y-delta*delta,b=q.x*d.x+q.y*d.y+radius*delta;
        float c=q.x*q.x+q.y*q.y-radius*radius,det=b*b-a*c;
        if(det<0)return 0;
        float root=sqrtf(det),stable=-b-copysignf(root,b);
        for(int i=0;i<2;i++){
            float denom=i?stable:a;
            if(fabsf(denom)<1e-10f)continue;
            float side=(i?c:stable)/denom;
            if(side<=.0001f || side>=out->t || side>=t)continue;
            V hit=add(q,mul(d,side));
            if(hit.z<0 || hit.z>height)continue;
            t=side;normal=unit(v(hit.x,hit.y,slope*(p->rad-slope*hit.z)));
        }
        if(fabsf(d.z)>1e-7f){
            float cap=(height-q.z)/d.z;
            V pt=add(q,mul(d,cap));
            if(cap>.0001f && cap<t && pt.x*pt.x+pt.y*pt.y<=top*top){
                t=cap;normal=v(0,0,1);
            }
        }
        if(t>=out->t)return 0;
        float band=(q.z+d.z*t)*24.f/height;
        out->mat=(band>=9 && band<12)||(band>=16 && band<19)?WHITE:CONE_ORANGE;
        out->t=t;out->owner=p->owner;out->normal=normal;return 1;
    } else {
        V q=sub(r.o,p->a),n=p->dir;
        float dy=dot(r.d,n),oy=dot(q,n);
        V d=sub(r.d,mul(n,dy)),a=sub(q,mul(n,oy));
        float aa=dot(d,d),bb=dot(d,a),cc=dot(a,a)-p->rad*p->rad,det=bb*bb-aa*cc;
        if(aa>1e-9f && det>=0){
            float root=sqrtf(det);
            for(int i=0;i<2;i++){
                float side=(-bb+(i?root:-root))/aa,h=oy+dy*side;
                if(side>.0001f && h>=0 && h<=p->length && side<out->t){
                    t=side;normal=unit(add(a,mul(d,t)));break;
                }
            }
        }
        if(fabsf(dy)>1e-7f)for(int i=0;i<2;i++){
            float cap=((i?p->length:0)-oy)/dy;
            if(cap>.0001f&&cap<t&&cap<out->t){
                V x=add(a,mul(d,cap));if(dot(x,x)<=p->rad*p->rad){t=cap;normal=mul(n,i?1.f:-1.f);}
            }
        }
    }
    if(t<=.0001f||t>=out->t)return 0;
    out->t=t;out->mat=p->mat;out->owner=p->owner;out->normal=normal;return 1;
}
static int trace_shapes(Scene*s,Ray r,Hit*h,int shadow){
    if(!s->count)return 0;
    int stack[64],n=1,found=0;stack[0]=0;
    while(n){
        Node*b=&s->n[stack[--n]];float end;
        if(slab(r,b->lo,b->hi,h->t,&end)==1e8f)continue;
        if(!b->count){stack[n++]=b->right;stack[n++]=b->left;continue;}
        for(int k=0;k<b->count;k++){
            Shape *shape=&s->s[s->ids[b->start+k]];
            if(shadow && (shape->mat==PANEL || shape->mat==HOOD))continue;
            if(!intersect(shape,r,h))continue;
            if(shadow)return 1;found=1;
        }
    }
    return found;
}
/* The room acceleration tree stays in world coordinates. Robot geometry stays
   in its own body frame, including boxes, ellipsoids and their surface normals. */
static V body_vector(Scene*s,V w){
    return v(s->heading_cos*w.x-s->heading_sin*w.y,
             s->heading_sin*w.x+s->heading_cos*w.y,w.z);
}
static V body_point(Scene*s,V w){return body_vector(s,sub(w,s->robot_origin));}
static int trace(Scene*s,Ray r,Hit*h,int shadow){
    int found=trace_shapes(s,r,h,shadow);
    if(!shadow && s->venue){
        V end=add(r.o,mul(r.d,h->t));
        if(fabsf(end.x)>3.8f || fabsf(end.y)>4.24f || end.z>4.3f ||
           fabsf(r.o.x)>3.8f || fabsf(r.o.y)>4.24f || r.o.z>4.3f)
            found|=trace_shapes(s->venue,r,h,0);
    }
    if(!s->robot || (!s->external && !shadow) || (found && shadow))return found;
    Ray local=ray(body_point(s,r.o),body_vector(s,r.d));
    if(!trace_shapes(s->robot,local,h,shadow))return found;
    V n=h->normal;
    h->normal=v(s->heading_cos*n.x+s->heading_sin*n.y,
                -s->heading_sin*n.x+s->heading_cos*n.y,n.z);
    return 1;
}
static void stool(Scene*s,float x,float y,float h,float w){
    tube(s,v(x,y,.93f*h),v(x,y,.97f*h),.47f*w,CHROME);
    oval(s,v(x,y,.965f*h),v(.5f*w,.5f*w,.035f*h),SEAT);
    for(int i=0;i<4;i++){
        float a=(i+.5f)*1.5707963f,b=a+1.5707963f;
        float cx=cosf(a),cy=sinf(a);
        V foot=v(x+.57f*w*cx,y+.57f*w*cy,0),knee=v(x+.37f*w*cx,y+.37f*w*cy,.95f*h);
        tube(s,foot,knee,fminf(.032f*w,.045f*h),CHROME);
        tube(s,foot,add(foot,v(0,0,.05f*h)),.04f*w,RUBBER);
        tube(s,v(x+.499f*w*cx,y+.499f*w*cy,.34f*h),v(x+.499f*w*cosf(b),y+.499f*w*sinf(b),.34f*h),.019f*w,CHROME);
    }
}
/* Freestanding perimeter boards, overhead lighting bridge and officials' desks.
   The printed competition mat and task objects stay inside this perimeter. */
static void arena(Scene *s){
    for(int sign=-1;sign<=1;sign+=2){
        float y=sign*4.43f, x=sign*3.98f;
        box(s,v(-3.96f,y-.016f,.09f),v(3.96f,y+.016f,.83f),BANNER);
        box(s,v(x-.016f,-4.41f,.09f),v(x+.016f,4.41f,.83f),BANNER);
        for(int i=0;i<2;i++){
            float h=i?.845f:.078f;
            tube(s,v(-3.96f,y,h),v(3.96f,y,h),.018f,RAIL);
            tube(s,v(x,-4.41f,h),v(x,4.41f,h),.018f,RAIL);
        }
        for(int i=-2;i<=2;i++){
            float px=i*1.98f, py=i*2.205f;
            tube(s,v(px,y,0),v(px,y,.86f),.023f,RAIL);
            tube(s,v(x,py,0),v(x,py,.86f),.023f,RAIL);
            box(s,v(px-.065f,y-.15f,0),v(px+.065f,y+.15f,.027f),RUBBER);
            box(s,v(x-.15f,py-.065f,0),v(x+.15f,py+.065f,.027f),RUBBER);
        }
        for(int i=-1;i<=1;i++){
            float yy=i*3.98f;
            box(s,v(x-.13f,yy-.10f,.85f),v(x+.13f,yy+.10f,5.5f),UPRIGHT);
            if(sign<0)continue;
            box(s,v(-4.48f,yy-.11f,4.83f),v(4.48f,yy+.11f,5.12f),UPRIGHT);
            for(int j=-3;j<=3;j++){
                float a=j*1.18f;
                tube(s,v(a-.59f,yy,4.84f),v(a,yy,4.47f),.018f,RAIL);
                tube(s,v(a,yy,4.47f),v(a+.59f,yy,4.84f),.018f,RAIL);
            }
            tube(s,v(-4.4f,yy,4.47f),v(4.4f,yy,4.47f),.035f,RAIL);
        }
    }
    for(int i=-1;i<=1;i+=2){
        float x=i*1.63f, y=4.77f;
        box(s,v(x-1.2f,y-.22f,0),v(x+1.2f,y+.22f,.76f),FELT);
        box(s,v(x-1.22f,y-.24f,.76f),v(x+1.22f,y+.24f,.80f),STEEL);
        for(int j=-1;j<=1;j+=2){
            float u=x+j*.48f;
            box(s,v(u-.22f,y-.04f,.98f),v(u+.22f,y,.01f+1.25f),MONITOR);
            box(s,v(u-.033f,y,.80f),v(u+.033f,y+.05f,1.08f),RUBBER);
            box(s,v(u-.21f,y+.15f,.64f),v(u+.21f,y+.23f,1.02f),FELT);
        }
    }
}

static void load_lights(Scene *s){
    for(int i=0;i<3;i++){
        Prop p=s->props[25+i];
        Lamp *lamp=&s->lamps[i];
        lamp->position=v(p.x,p.y,p.z);
        float tint=clamp((p.h-5200.f)/2200.f,-1,1);
        lamp->colour=v(1.f-.14f*tint,1.f-.035f*fabsf(tint),1.f+.20f*tint);
        lamp->power=p.visible?clamp(p.w,0,2.5f):0;
        if(!p.visible || !s->external)continue;
        s->owner=25+i;
        V c=lamp->position;
        box(s,add(c,v(-.295f,-.142f,.007f)),add(c,v(.295f,.142f,.052f)),HOOD);
        box(s,add(c,v(-.275f,-.125f,-.005f)),add(c,v(.275f,.125f,.008f)),PANEL);
        for(int j=-1;j<=1;j+=2){
            V a=add(c,v(j*.225f,0,.05f));
            tube(s,a,v(a.x,a.y,s->contest?5.54f:2.59f),.004f,HOOD);
        }
    }
    s->owner=0;
}
static void room(Scene*s){
    /* Door, timber jamb, door panels, lever and nearby wall plate. */
    box(s,v(-.72f,4.375f,0),v(.38f,4.4f,2.19f),FRAME);
    box(s,v(-.677f,4.354f,.016f),v(.335f,4.375f,2.15f),DOOR);
    for(int i=0;i<2;i++)box(s,v(-.59f,4.349f,.14f+i*1.0f),v(.246f,4.354f,.94f+i*1.0f),WHITE);
    tube(s,v(.226f,4.31f,.94f),v(.226f,4.355f,.94f),.023f,CHROME);
    tube(s,v(.14f,4.301f,.94f),v(.23f,4.301f,.94f),.009f,CHROME);
    box(s,v(.5f,4.385f,1.1f),v(.571f,4.4f,1.176f),WHITE);
    /* Tall back stool and low side stool, outside the initial one-metre gate. */

    /* Window frame with a frosted pane, sill and narrow mullions on the left. */
    box(s,v(-1.501f,.48f,.87f),v(-1.479f,2.88f,2.03f),FRAME);
    box(s,v(-1.478f,.515f,.91f),v(-1.47f,2.845f,1.99f),FLUOR);
    for(int i=0;i<3;i++)box(s,v(-1.473f,.54f+.76f*i,.90f),v(-1.451f,.563f+.76f*i,2.f),WHITE);
    box(s,v(-1.50f,.43f,.846f),v(-1.39f,2.93f,.882f),WHITE);
    /* Steel bench with plywood top, lower shelf and two storage cartons. */
    box(s,v(.84f,3.09f,.75f),v(1.44f,4.16f,.794f),TOP);
    for(int i=0;i<4;i++){
        float x=i%2?1.39f:.89f,y=i/2?4.11f:3.15f;
        box(s,v(x-.016f,y-.016f,0),v(x+.016f,y+.016f,.75f),STEEL);
    }
    box(s,v(.865f,3.12f,.17f),v(1.416f,4.13f,.19f),STEEL);
    box(s,v(.92f,3.22f,.19f),v(1.32f,3.60f,.46f),CRATE);
    box(s,v(1.f,3.71f,.19f),v(1.35f,4.02f,.4f),CRATE);
    /* Instrument on the bench: display, control bezel and rotary knobs. */
    box(s,v(.97f,3.48f,.802f),v(1.33f,3.69f,.999f),HOUSING);
    box(s,v(.983f,3.474f,.825f),v(1.196f,3.48f,.979f),RUBBER);
    box(s,v(.993f,3.471f,.835f),v(1.187f,3.475f,.968f),LENS);
    for(int i=0;i<3;i++)tube(s,v(1.255f+i%2*.042f,3.458f,.862f+i/2*.066f),
                               v(1.255f+i%2*.042f,3.484f,.862f+i/2*.066f),.014f,STEEL);
    /* An extension lead loops alongside the wall behind the stool. */
    for(int i=0;i<28;i++){
        float a=i*.32f,b=(i+1)*.32f;
        V p=v(.67f+cosf(a)*.21f,3.84f+.085f*sinf(a)+.007f*i,.009f+.001f*i);
        V q=v(.67f+cosf(b)*.21f,3.84f+.085f*sinf(b)+.007f*(i+1),.010f+.001f*i);
        tube(s,p,q,.006f,CABLE);
    }
    box(s,v(-1.499f,2.31f,.29f),v(-1.484f,2.43f,.365f),WHITE);
}
/* In the stance part of a diagonal trot, move the foot against the body twist.
   During swing the smooth return has matching velocity at lift-off and contact. */
static V robot_foot(int side,int fore,float f,float phase,float moving,
                    float forward,float lateral,float yaw_rate,float hz){
    const float stance=.58f;
    float t=fract(phase/6.2831853f+(fore==(side>0)?0.f:.5f));
    float u=clamp((t-stance)/(1.f-stance),0.f,1.f);
    float travel=(.5f*stance-t+u*u*(3.f-2.f*u))/hz;
    float arch=4.f*u*(1.f-u);
    float y=fore?-.105f:-.424f;
    float sideways=lateral+yaw_rate*(y+.27f);
    /* Narrow the neutral stance for side steps, keeping the pads under the shoulders. */
    float width=.158f-moving*clamp(fabsf(sideways)*.31f/hz-.020f,0.f,.055f);
    float x=side*width;
    float dx=sideways*travel;
    float dy=(forward-yaw_rate*x)*travel;
    float lift=moving*(.032f+.016f*(hz-1.1f))*arch*arch;
    return v(clamp(x+moving*dx,-.180f,.180f),f+y+moving*clamp(dy,-.08f,.08f),.021f+lift);
}

/* Two rigid links meet at the backward-facing knee. The bend vector is
   perpendicular to the hip-to-ankle line, including when the foot moves sideways. */
static V robot_knee(V hip,V ankle){
    const float thigh=.165f,shin=.171f;
    V delta=sub(ankle,hip);
    float distance=sqrtf(dot(delta,delta));
    V axis=mul(delta,1.f/distance);
    V bend=unit(v(0,axis.z,-axis.y));
    float along=(thigh*thigh-shin*shin+distance*distance)/(2.f*distance);
    float offset=sqrtf(fmaxf(0.f,thigh*thigh-along*along));
    return add(add(hip,mul(axis,along)),mul(bend,offset));
}

static void robot_leg(Scene*s,int side,V hip,V ankle){
    V knee=robot_knee(hip,ankle);
    V out=v((float)side,0,0);
    V motor=add(hip,mul(out,.027f));
    tube(s,add(hip,mul(out,-.051f)),motor,.049f,RUBBER);
    tube(s,motor,add(motor,mul(out,.008f)),.043f,STEEL);
    tube(s,add(motor,mul(out,.008f)),add(motor,mul(out,.011f)),.028f,HOUSING);
    tube(s,add(motor,mul(out,.011f)),add(motor,mul(out,.013f)),.014f,RUBBER);
    for(int i=0;i<4;i++){
        float a=i*1.5707963f+.7853982f;
        V cap=add(motor,v(side*.008f,.035f*cosf(a),.035f*sinf(a)));
        tube(s,cap,add(cap,mul(out,.002f)),.0035f,PEG);
    }
    /* Split covers and a dark axle leave the joint articulation visible. */
    tube(s,hip,knee,.026f,HOUSING);
    tube(s,add(blend(hip,knee,.21f),mul(out,.021f)),
           add(blend(hip,knee,.83f),mul(out,.021f)),.009f,STEEL);
    tube(s,add(knee,mul(out,-.024f)),add(knee,mul(out,.028f)),.032f,RUBBER);
    tube(s,add(knee,mul(out,.028f)),add(knee,mul(out,.031f)),.023f,STEEL);
    tube(s,add(knee,mul(out,.031f)),add(knee,mul(out,.033f)),.010f,PEG);
    tube(s,knee,ankle,.014f,STEEL);
    tube(s,blend(knee,ankle,.14f),blend(knee,ankle,.24f),.016f,STRIPE);
    tube(s,add(knee,mul(out,-.018f)),add(blend(knee,ankle,.84f),mul(out,-.013f)),.006f,HOUSING);
    tube(s,blend(knee,ankle,.81f),ankle,.017f,RUBBER);
    oval(s,ankle,v(.019f,.029f,.021f),RUBBER);
}

static void robot(Scene*s,float f,float phase,float moving,float forward,float lateral,float yaw_rate){
    float speed=sqrtf(forward*forward+lateral*lateral)+.22f*fabsf(yaw_rate);
    float hz=fminf(2.2f,1.1f+2.25f*speed);
    float sway=.004f*moving*sinf(phase);
    float z=.29f-.0045f*moving*cosf(2.f*phase);
    /* Isolated rubber undertray, upper shell, removable battery and heat sink. */
    oval(s,v(sway,f-.27f,z),v(.142f,.267f,.074f),RUBBER);
    box(s,v(sway-.123f,f-.464f,z-.029f),v(sway+.123f,f-.075f,z+.033f),RUBBER);
    oval(s,v(sway,f-.27f,z+.041f),v(.146f,.263f,.062f),HOUSING);
    box(s,v(sway-.103f,f-.43f,z+.067f),v(sway+.103f,f-.106f,z+.099f),HOUSING);
    box(s,v(sway-.076f,f-.38f,z+.097f),v(sway+.076f,f-.17f,z+.104f),RUBBER);
    for(int i=0;i<10;i++){
        float y=f-.371f+i*.020f;
        box(s,v(sway-.068f,y,z+.104f),v(sway+.068f,y+.009f,z+.109f),STEEL);
    }
    /* Rear service connectors and indicator bar. */
    box(s,v(sway-.077f,f-.536f,z-.012f),v(sway+.077f,f-.486f,z+.038f),STEEL);
    box(s,v(sway-.065f,f-.538f,z-.006f),v(sway+.065f,f-.535f,z+.031f),RUBBER);
    for(int i=0;i<2;i++){
        float x=sway-.046f+i*.035f;
        tube(s,v(x,f-.539f,z+.012f),v(x,f-.538f,z+.012f),.010f,PEG);
    }
    box(s,v(sway+.018f,f-.540f,z+.009f),v(sway+.055f,f-.538f,z+.016f),LED);
    /* A recessed stereo bar with individual lens bezels. */
    box(s,v(sway-.089f,f-.121f,z+.073f),v(sway+.089f,f-.073f,z+.126f),STEEL);
    box(s,v(sway-.084f,f-.074f,z+.078f),v(sway+.084f,f-.070f,z+.121f),RUBBER);
    for(int i=-1;i<=1;i++){
        float x=sway+i*.059f;
        tube(s,v(x,f-.070f,z+.1f),v(x,f-.067f,z+.1f),i?.017f:.012f,PEG);
        tube(s,v(x,f-.067f,z+.1f),v(x,f-.065f,z+.1f),i?.014f:.009f,LENS);
    }
    for(int side=-1;side<=1;side+=2){
        float x=sway+side*.093f;
        tube(s,v(x,f-.399f,z+.097f),v(x,f-.145f,z+.097f),.007f,STEEL);
        for(int i=0;i<2;i++){
            float y=f-.401f+.260f*i;
            tube(s,v(x,y,z+.090f),v(x,y,z+.107f),.009f,RUBBER);
            tube(s,v(x,y,z+.107f),v(x,y,z+.109f),.004f,PEG);
        }
        x=sway+side*.139f;
        tube(s,v(x,f-.363f,z+.038f),v(x,f-.17f,z+.038f),.009f,STEEL);
        tube(s,v(x+side*.006f,f-.346f,z+.039f),v(x+side*.006f,f-.194f,z+.039f),.005f,STRIPE);
        for(int fore=0;fore<2;fore++){
            V hip=v(sway+side*.152f,f+(fore?-.090f:-.445f),z-.009f);
            V ankle=robot_foot(side,fore,f,phase,moving,forward,lateral,yaw_rate,hz);
            robot_leg(s,side,hip,ankle);
        }
    }
}
/* Infinite room surfaces share the same intersections in both cameras. */
static void plane(Hit*h,float t,int mat,V n){
    if(t>.0001f && t<h->t){h->t=t;h->mat=mat;h->normal=n;}
}
static Hit first(Scene*s,Ray r){
    Hit h={50,WALL,{0,-1,0}};
    if(r.d.z<0)plane(&h,-r.o.z*r.inv.z,FLOOR,v(0,0,1));
    if(r.d.z>0)plane(&h,((s->contest?5.6f:2.6f)-r.o.z)*r.inv.z,WALL,v(0,0,-1));
    if(r.d.y>0)plane(&h,((s->contest?5.f:4.4f)-r.o.y)*r.inv.y,WALL,v(0,-1,0));
    if(r.d.y<0)plane(&h,((s->contest?-5.f:-3.f)-r.o.y)*r.inv.y,WALL,v(0,1,0));
    float sign=r.d.x>0?1.f:-1.f;
    plane(&h,((s->contest?4.5f:1.5f)*sign-r.o.x)*r.inv.x,WALL,v(-sign,0,0));
    if(h.mat==WALL && r.o.z+h.t*r.d.z<.094f)h.mat=TRIM;
    trace(s,r,&h,0);return h;
}
static uint32_t mix32(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
static float hash(int x,int y){return (mix32((uint32_t)x*324217u+(uint32_t)y*15343u)&65535)/65535.f;}
static float noise(float x,float y){
    int i=(int)floorf(x),j=(int)floorf(y);float a=fract(x),b=fract(y);
    a=a*a*(3-2*a);b=b*b*(3-2*b);
    float l=hash(i,j),r=hash(i+1,j),u=hash(i,j+1),w=hash(i+1,j+1);
    return (l+(r-l)*a)*(1-b)+(u+(w-u)*a)*b;
}
static const uint8_t *wood;
static int wood_w, wood_h;
static const uint8_t *mat_pixels;
static int mat_w,mat_h;
static const uint8_t *print_pixels;
static int print_w,print_h;
__declspec(dllexport) void venue_texture(const uint8_t *pixels,int w,int h){print_pixels=pixels;print_w=w;print_h=h;}
__declspec(dllexport) void field_texture(const uint8_t *pixels,int w,int h){mat_pixels=pixels;mat_w=w;mat_h=h;}
__declspec(dllexport) void floor_texture(const uint8_t *pixels,int w,int h){wood=pixels;wood_w=w;wood_h=h;}
static V sample_print(const uint8_t *pixels,int w,int h,float u,float t){
    float x=clamp(u,0,1)*(w-1),y=clamp(t,0,1)*(h-1);
    int ix=(int)x,iy=(int)y;
    if(ix>=w-1)ix=w-2;
    if(iy>=h-1)iy=h-2;
    const uint8_t *a=pixels+3*(iy*w+ix),*b=a+3*w;
    V row1=blend(v(a[0],a[1],a[2]),v(a[3],a[4],a[5]),x-ix);
    V row2=blend(v(b[0],b[1],b[2]),v(b[3],b[4],b[5]),x-ix);
    return blend(row1,row2,y-iy);
}
static V venue_wall(V p,V n){
    if(n.z<-.5f){
        if(fract(p.x*1.8f)<.06f || fract(p.y*.8f)<.025f)return v(72,81,91);
        return v(132,145,152);
    }
    float u=fabsf(n.y)>.5f?-p.x*n.y:p.y*n.x;
    if(p.z>3.0f && p.z<4.6f){
        if(fract(u*1.35f)<.05f || fract((p.z-3)*1.25f)<.045f)return v(43,55,70);
        return mul(v(194,219,229),.87f+.15f*fract((p.z-3)*1.25f));
    }
    if(p.z<.24f || fabsf(p.z-2.97f)<.04f)return v(35,55,69);
    if(p.z<1.16f)return v(62,87,106);
    if(fract(u*.88f)<.014f || fract(p.z*1.2f)<.012f)return v(113,128,138);
    float ribs=fract(u*13.f);
    return mul(v(180,191,195),ribs<.12f?.86f:1.f);
}
static V surface(Scene *s,int mat,V p,V n,int owner){
    /* Front face of the free-standing practice panel in room space. */
    if(mat>=GAUGE_BOARD){
        const float *q=s->plates+7*(mat-GAUGE_BOARD);
        if(-q[3]*n.y<.9f)return v(95,98,98);
        float u=clamp(.5f+q[3]*(p.x-q[0])/q[4],0,1),t=clamp(.5f-(p.z-q[2])/q[5],0,1);
        int tile=(int)q[6],tw=s->board_w/3,th=s->board_h/4;
        int col=(tile%3)*tw+(int)(u*(tw-1)),row=(tile/3)*th+(int)(t*(th-1));
        const uint8_t *px=s->board+3*(row*s->board_w+col);
        return v(px[0],px[1],px[2]);
    }
    if(mat==BANNER){
        float u=fabsf(n.y)>.8f?.5f-p.x*n.y/3.96f:.5f+p.y*n.x/4.41f;
        return sample_print(print_pixels,print_w,print_h,fract(u),(.83f-p.z)/.74f);
    }
    if(mat==RAIL)return v(157,171,178);
    if(mat==UPRIGHT || mat==HOOD)return v(56,68,79);
    if(mat==PANEL)return v(247,247,240);
    if(mat==FELT)return mul(v(46,70,91),.92f+.09f*sinf(p.x*61));
    if(mat==MONITOR)return v(34,40,47);
    if(mat==ENCLOSURE){
        Prop q=s->props[owner];
        float u=fabsf(n.y)>.5f?p.x-q.x:p.y-q.y;
        float edge=fminf(.25f-fabsf(u),fminf(p.z,.5f-p.z));
        if(n.z>.5f)edge=.25f-fmaxf(fabsf(p.x-q.x),fabsf(p.y-q.y));
        if(edge<.009f)return v(58,78,91);
        if(edge<.013f)return v(167,177,182);
        if(fabsf(n.x)>.5f && p.z<.14f && p.z>.064f && fabsf(u)<.158f && fract(p.z*80.f)<.4f)
            return v(42,54,63);
        if(n.z<.5f && fabsf(u)>.208f && fabsf(u)<.223f && fabsf(p.z-.25f)<.02f)return v(44,56,59);
        return v(128,147,156);
    }
    if(s->contest && (mat==WALL||mat==TRIM))return venue_wall(p,n);
    static const float palette[][3]={{155,96,67},{219,220,210},{123,71,45},{194,202,191},{158,169,164},
        {159,48,36},{42,48,50},{79,90,92},{186,191,180},{210,135,48},{37,57,69},{89,218,201},
        {183,134,83},{111,117,107},{226,238,232},{182,191,188},{50,83,98},{159,123,88},{223,225,216},{169,122,76}};
    if(mat==CONE_ORANGE)return mul(v(250,100,20),p.z<.033f?.83f:1.f);
    if(mat==BLOCK_RED)return v(203,35,44);
    if(mat==BLOCK_GREEN)return v(32,153,63);
    V base=v(palette[mat][0],palette[mat][1],palette[mat][2]);
    if(mat==FLOOR){
        if(s->contest && mat_pixels){
            float u=p.x/5.f+.5f,t=.5f-p.y/7.f;
            float edge=fminf(2.5f-fabsf(p.x),3.5f-fabsf(p.y));
            float grain=hash((int)floorf(p.x*395),(int)floorf(p.y*395))-.5f;
            if(edge<-.025f){
                float joint=fminf(fract(p.x*1.25f),fract(p.y*1.25f));
                return mul(v(116,130,141),(.96f+.07f*noise(p.x*5,p.y*5)+.12f*grain)*(joint<.007f?.70f:1.f));
            }
            if(edge<.004f)return mul(v(64,74,83),.96f+.14f*grain);
            return mul(sample_print(mat_pixels,mat_w,mat_h,u,t),.985f+.054f*grain);
        }
        float lane=(p.x+1.5f)/.194f;
        int i=(int)floorf(lane);float along=p.y*.87f+hash(i,8),across=fract(lane);
        int j=(int)floorf(along);float tone=hash(i,j);
        float drift=noise(p.x*21,p.y*1.7f);
        float grain=noise(p.x*740+9*drift,p.y*7)+noise(p.x*100+3*drift,p.y*1.9f);
        float seam=fminf(fminf(across,1-across)*.194f,fminf(fract(along),1-fract(along))/.87f);
        if(wood){
            int u=(int)((.02f+.96f*(i%2?across:1-across))*(wood_w-1));
            int t=(int)(fract((j%2?-1:1)*along+hash(i,j+7))*wood_h);
            const uint8_t *tex=wood+3*(t*wood_w+u);base=v(tex[0]*1.18f,tex[1]*1.12f,tex[2]*1.05f);
        }
        return mul(base,(.88f+.19f*tone+.08f*(grain-1))*(.78f+.22f*clamp(seam/.0022f,0,1)));
    }
    if(mat==CRATE && owner>=19 && owner<=22){
        float u=p.x-s->props[owner].x,w=p.y-s->props[owner].y;
        float edge=.25f-fabsf(fabsf(n.x)>.8f?w:u);
        if(n.z>.5f)edge=.25f-fmaxf(fabsf(u),fabsf(w));
        if(edge<.003f)return v(95,72,51);
        base=mul(v(193,153,107),.945f+.10f*noise((p.x+p.y)*145,p.z*290+p.y*17));
        if(fabsf(n.x)<.5f && fabsf(u)<.029f && p.z>.41f)
            base=fabsf(u)<.002f && n.z>.5f?v(106,84,59):v(217,181,126);
        if(n.z<.5f && (p.z<.008f||p.z>.492f))base=mul(base,.84f);
    }
    if(mat==TOP){
        float grain=noise(16*p.x,165*p.y+145*p.z);
        if(owner==14 && n.z<.5f){
            if(p.z>.465f || p.z<.035f)return v(61,78,87);
            if(p.z>.452f)return v(193,201,203);
        }
        base=mul(v(170,142,112),.90f+.16f*grain);
    }
    if(mat==PARCEL){
        float u=(p.x-s->lateral)/s->width+.5f,w=(p.y-s->target)/s->width,h=p.z/s->height;
        if(fabsf(n.x)>.8f)u=w;
        float weave=noise(p.x*214+p.y*214,p.z*380);
        base=mul(base,.93f+.09f*weave);
        if(n.z>.8f || fabsf(n.y)>.8f){
            if(fabsf(u-.50f)<.11f)base=blend(base,v(208,171,117),.53f);
            if(n.z>.8f&&fabsf(u-.50f)<.009f)base=mul(base,.52f);
        }
        if(n.z<.5f && u>.12f && u<.70f && h>.52f && h<.73f){
            base=v(218,211,188);
            int bar=(int)floorf((u-.15f)*94.f);
            if(h>.56f&&h<.65f&&u>.18f&&u<.64f&&hash(bar,41)>.45f)base=v(59,58,52);
            if(h>.683f&&h<.696f&&u>.18f&&u<.48f)base=v(100,93,80);
        }
    }
    if(mat==SEAT)base=mul(base,1+.05f*(noise(p.x*66,p.y*66)-.5f));
    return base;
}
/* Evaluate the finite light segment, so geometry behind a lamp never casts a shadow.
   Resting overview frames use a wider emitter sample pattern than live frames. */
static float visibility(Scene *s,V start,V to_lamp,int reflection){
    if(reflection)return 1.f;
    static const V samples[]={{0,0,0},{-.194f,-.071f,0},{.194f,.071f,0},
                              {-.102f,.101f,0},{.102f,-.101f,0}};
    int count=s->quality?5:1,lit=0;
    for(int i=0;i<count;i++){
        Hit blocker={.9999f,0,{0,0,0}};
        if(!trace(s,ray(start,add(to_lamp,samples[i])),&blocker,1))lit++;
    }
    return (float)lit/count;
}

static float ground_contact(Scene *s,V p){
    float edge=fminf((s->contest?4.5f:1.5f)-fabsf(p.x),
                     s->contest?5.f-fabsf(p.y):fminf(p.y+3.f,4.4f-p.y));
    float ao=.20f*clamp(1.f-edge*4.f,0,1);
    if(s->robot){
        V q=body_point(s,p);
        float x=q.x/.32f,y=(q.y+.27f)/.45f;
        ao+=.33f*clamp(1.f-x*x-y*y,0,1);
        float dx=fabsf(q.x)-.165f,dy=fabsf(q.y+.27f)-.18f;
        ao+=.24f*clamp(1.f-95.f*(dx*dx+dy*dy),0,1);
    }
    for(int i=2;i<=24;i++){
        if((i>=4 && i<=9)||(i>=15 && i<=18))continue;
        const Prop *obj=&s->props[i];
        if(!obj->visible)continue;
        float dx=fabsf(p.x-obj->x)-obj->w*.5f;
        float dy=fabsf(p.y-obj->y)-(i==14?.3f:obj->w*.5f);
        float distance=fmaxf(dx,dy);
        if(distance<.16f){
            float scale=(i==3 || i>=23)?.13f:.38f;
            float t=clamp(1.f-distance*6.25f,0,1);
            ao+=scale*t*t;
        }
    }
    return 1.f-fminf(ao,.55f);
}

static V light(Scene*s,Ray r,Hit h,int reflection){
    V p=add(r.o,mul(r.d,h.t)),n=h.normal,eye=unit(mul(r.d,-1));
    if(h.mat==LED)return v(68,242,202);
    if(h.mat==FLUOR)return v(225,239,247);
    if(h.mat==PANEL){
        Lamp *lamp=&s->lamps[h.owner-25];
        return mul(lamp->colour,clamp(115.f+174.f*lamp->power,115,298));
    }
    V base=surface(s,h.mat,p,n,h.owner);
    int floor=h.mat==FLOOR;
    float bounce=.615f+.045f*n.z;
    if(!s->contest)bounce+=.097f*clamp(1.f-(p.x+1.5f)*.26f-fabsf(p.y-1.8f)*.10f,0,1);
    if(h.mat==WALL || h.mat==TRIM){
        bounce-=.10f*expf(-6*fmaxf(0,p.z));
        if(s->contest && p.z>3.0f && p.z<4.6f && base.x>130)return base;
    }
    if(h.mat>=GAUGE_BOARD)bounce+=.11f;
    if(h.mat==BANNER)bounce+=.08f;
    float strength=5.f;
    int gloss=4;
    if(h.mat==CHROME||h.mat==LENS||h.mat==PEG){strength=145;gloss=7;}
    if(h.mat==STEEL||h.mat==RAIL||h.mat==SEAT){strength=65;gloss=6;}
    if(h.mat==CONE_ORANGE||h.mat==HOUSING){strength=46;gloss=5;}
    if(floor){strength=s->contest?12.f:33.f;gloss=5;}
    V result=mul(base,bounce);
    V offset=add(p,mul(n,.0008f));
    for(int i=0;i<3;i++){
        Lamp lamp=s->lamps[i];
        if(lamp.power<.001f)continue;
        V delta=sub(lamp.position,p);
        float d2=dot(delta,delta);
        V direction=mul(delta,1.f/sqrtf(d2+.00001f));
        float diffuse=fmaxf(0,dot(n,direction));
        if(diffuse<.001f || direction.z<-.1f)continue;
        float power=lamp.power*(s->contest?6.8f:4.6f)/((s->contest?7.5f:5.f)+d2);
        float vis=visibility(s,offset,delta,reflection);
        if(vis==0)continue;
        float glint=fmaxf(0,dot(n,unit(add(eye,direction))));
        for(int j=0;j<gloss;j++)glint*=glint;
        float spec=strength*2.35f*glint;
        V direct=add(mul(base,diffuse*(floor?.78f:.95f)),v(spec,spec,spec));
        result=add(result,mul(v(direct.x*lamp.colour.x,direct.y*lamp.colour.y,
                                direct.z*lamp.colour.z),power*vis));
    }
    if(floor)result=mul(result,ground_contact(s,p));
    if(h.mat==WALL || h.mat==WHITE || h.mat==DOOR){
        float grain=.985f+.03f*noise(p.x*13+p.y*13,p.z*12);
        result=mul(result,grain*(.92f+.08f*clamp(p.z*1.8f,0,1)));
    }
    /* Compress highlights while retaining colour ratios on signs and objects. */
    float peak=fmaxf(result.x,fmaxf(result.y,result.z));
    if(peak>213.f)result=mul(result,(213.f+42.f*(peak-213.f)/(peak-171.f))/peak);
    return result;
}
typedef struct {
    Scene *s;
    int w,h,external;
    float fx,fy,cx,cy;
    V o,right,down,ahead;
    uint8_t *rgb;
    uint16_t *depth;
    uint8_t *owner_map;
    volatile LONG next;
} Pass;

static void shade_rows(Pass *pass){
    Scene *s=pass->s;
    int w=pass->w,h=pass->h,external=pass->external;
    float fx=pass->fx,fy=pass->fy,cx=pass->cx,cy=pass->cy;
    V o=pass->o,right=pass->right,down=pass->down,ahead=pass->ahead;
    uint8_t *rgb=pass->rgb;uint16_t *depth=pass->depth;
    for(;;){
        int row0=(int)InterlockedExchangeAdd(&pass->next,4);
        if(row0>=h)break;
        int row1=row0+4<h?row0+4:h;
    for(int y=row0;y<row1;y++){
        V row=add(ahead,mul(down,(y-cy)/fy));
        for(int x=0;x<w;x++){
            Ray r=ray(o,add(row,mul(right,(x-cx)/fx)));
            Hit hit=first(s,r);
            if(pass->owner_map)pass->owner_map[y*w+x]=(uint8_t)hit.owner;
            V c=light(s,r,hit,0);
            if((hit.mat==FLOOR && !s->contest && s->quality) || hit.mat==CHROME || hit.mat==LENS){
                V p=add(r.o,mul(r.d,hit.t)),n=hit.normal;
                Ray reflected=ray(add(p,mul(n,.001f)),sub(r.d,mul(n,2*dot(r.d,n))));
                Hit other=first(s,reflected);
                float grazing=1-fabsf(dot(unit(r.d),n));
                float coefficient=hit.mat==FLOOR?.035f+.15f*grazing*grazing:hit.mat==CHROME?.54f:.32f;
                c=blend(c,light(s,reflected,other,1),coefficient);
            }
            if(external && hit.mat==FLOOR){
                V p=body_point(s,add(r.o,mul(r.d,hit.t)));float f=p.y;
                if(f>=0 && f<=1 && fabsf(p.x)<=.25f){
                    int edge=fabsf(p.x)>.242f||f>.987f;
                    c=blend(c,v(32,185,155),edge?.87f:.13f);
                }
            }
            int i=y*w+x;
            rgb[3*i]=(uint8_t)clamp(c.x,0,255);rgb[3*i+1]=(uint8_t)clamp(c.y,0,255);rgb[3*i+2]=(uint8_t)clamp(c.z,0,255);
            if(depth)depth[i]=(uint16_t)clamp(floorf(hit.t*1000+.5f),0,65535);
        }
    }
}

}
static VOID CALLBACK worker(PTP_CALLBACK_INSTANCE instance,PVOID context,PTP_WORK work){
    (void)instance;(void)work;shade_rows((Pass*)context);
}
/* Each row is visible, centre X, centre Y, base Z, width and height.
   Row numbers are stable editor IDs from scene_objects.py. */
__declspec(dllexport) void draw_lite3_lit(int w,int h,float fx,float fy,float cx,float cy,
    const float *pose,float robot_right,float robot_forward,float heading_rad,
    const float *motion,int external,int quality,const uint8_t *board,int board_w,int board_h,
    const float *plates,const uint8_t *owners,int count,int contest,const Prop *props,
    uint8_t *rgb,uint16_t *depth,uint8_t *owner_map){
    Scene s;memset(&s,0,sizeof(s));s.contest=contest;
    s.external=external;s.quality=quality;s.props=props;
    Scene venue;
    if(contest){
        memset(&venue,0,sizeof(venue));
        arena(&venue);
        build(&venue,0,venue.count);
        s.venue=&venue;
    }else room(&s);
    load_lights(&s);
    for(int id=2;id<=24;id++){
        const Prop p=props[id];
        if(!p.visible)continue;
        s.owner=id;
        float x=p.x,y=p.y,z=p.z;
        if(id==2){
            s.target=y-p.w*.5f;s.lateral=x;s.height=p.h;s.width=p.w;
            box(&s,v(x-p.w*.5f,y-p.w*.5f,z),v(x+p.w*.5f,y+p.w*.5f,z+p.h),PARCEL);
        }else if(id==3 || id>=23){
            stool(&s,x,y,p.h,p.w);
        }else if(id==10 || id==11){
            box(&s,v(x-.16f,y-.16f,0),v(x+.16f,y+.16f,.035f),CONE_ORANGE);
            shape(&s,FRUSTUM,v(x,y,.035f),v(x,y,.67f),.14f,CONE_ORANGE);
        }else if(id==12 || id==13 || (id>=19 && id<=22)){
            box(&s,v(x-.25f,y-.25f,0),v(x+.25f,y+.25f,.50f),id<=13?ENCLOSURE:CRATE);
        }else if(id==14){
            box(&s,v(x-.4f,y-.3f,0),v(x+.4f,y+.3f,.50f),TOP);
        }else if(id>=15 && id<=18){
            box(&s,v(x-.05f,y-.025f,z),v(x+.05f,y+.025f,z+.05f),id%2?BLOCK_RED:BLOCK_GREEN);
        }
    }
    s.robot_origin=v(robot_right,robot_forward,0);
    s.heading_cos=cosf(heading_rad);s.heading_sin=sinf(heading_rad);
    if(board && board_w>0 && board_h>0){
        s.board=board;s.board_w=board_w;s.board_h=board_h;s.plates=plates;
        for(int i=0;i<count;i++){
            s.owner=owners[i];
            int stand=s.owner>=4 && s.owner<=9;
            const float *q=plates+7*i;
            float x=q[0],y=q[1],z=q[2],rx=q[4]/2,rz=q[5]/2;
            box(&s,v(x-rx,y,z-rz),v(x+rx,y+q[3]*(stand?.008f:.0005f),z+rz),GAUGE_BOARD+i);
            if(stand)box(&s,v(x-.012f,y+.008f,0),v(x+.012f,y+.022f,z),STEEL);
        }
    }
    Scene dog;
    if(props[1].visible){
        memset(&dog,0,sizeof(dog));dog.owner=1;
        robot(&dog,0.f,motion[0],motion[1],motion[2],motion[3],motion[4]);
        build(&dog,0,dog.count);s.robot=&dog;
    }
    build(&s,0,s.count);
    V o=v(pose[0],pose[1],pose[2]),right=v(pose[3],pose[4],pose[5]);
    V down=v(pose[6],pose[7],pose[8]),ahead=v(pose[9],pose[10],pose[11]);
    Pass pass={&s,w,h,external,fx,fy,cx,cy,o,right,down,ahead,rgb,depth,owner_map,0};
    PTP_WORK work=CreateThreadpoolWork(worker,&pass,NULL);
    int threads=(int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if(threads>12)threads=12;
    if(work){for(int i=1;i<threads;i++)SubmitThreadpoolWork(work);}
    shade_rows(&pass);
    if(work){WaitForThreadpoolWorkCallbacks(work,FALSE);CloseThreadpoolWork(work);}
}
