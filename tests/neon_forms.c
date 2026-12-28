// Self-checks for NEON, CRC32 and branch forms used by real apps (Hytale's client and its PNG
// decoder): each result is compared with a scalar computation of the same thing.
#include <arm_neon.h>
#include <arm_acle.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma clang attribute push (__attribute__((target("crc,fullfp16,aes"))), apply_to = function)
static int fails;
#define CHECK(name, got, exp, n) do { if (memcmp(got, exp, n)) { fails++; printf("FAIL %s\n  got:", name); for (int _i=0;_i<(int)(n);_i++) printf(" %02x", ((uint8_t*)(got))[_i]); printf("\n  exp:"); for (int _i=0;_i<(int)(n);_i++) printf(" %02x", ((uint8_t*)(exp))[_i]); printf("\n"); } } while (0)
static uint32_t crc32_sw(uint32_t c, const uint8_t *p, int n) { for (int i=0;i<n;i++){ c^=p[i]; for(int k=0;k<8;k++) c = (c>>1) ^ (0xEDB88320u & -(c&1)); } return c; }
static uint64_t ushl_ref(uint64_t v, int8_t s, int bits) { uint64_t m = bits==64?~0ull:((1ull<<bits)-1); if (s >= bits || s <= -bits) return 0; return s>=0 ? (v<<s)&m : (v>>(-s)); }
static int64_t sshl_ref(int64_t v, int8_t s, int bits) { if (s >= bits) return 0; if (s <= -bits) return v<0?-1:0; uint64_t m = bits==64?~0ull:((1ull<<bits)-1); if (s>=0) { uint64_t r=((uint64_t)v<<s)&m; if (bits<64 && (r>>(bits-1))&1) r|=~m; return (int64_t)r; } return v>>(-s); }
static void part1(void) {
  uint8_t a[64], b[64], c[64]; for (int i=0;i<64;i++){ a[i]=(uint8_t)(i*37+11); b[i]=(uint8_t)(i*91+200); c[i]=(uint8_t)(i*13+7);} 
  volatile uint8_t *va=a; (void)va;
  // crc32b / crc32x
  { uint32_t h=0xffffffff; for(int i=0;i<8;i++) h=__crc32b(h,a[i]); uint32_t s=crc32_sw(0xffffffff,a,8); CHECK("crc32b",&h,&s,4);
    uint64_t w; memcpy(&w,a,8); uint32_t h2=__crc32d(0xffffffff,w); CHECK("crc32x",&h2,&s,4); }
  // uabd.8b/16b, uabdl.8h, sabd.4s
  { uint8x16_t x=vld1q_u8(a), y=vld1q_u8(b); uint8_t g[16], e[16]; vst1q_u8(g, vabdq_u8(x,y)); for(int i=0;i<16;i++) e[i]= a[i]>b[i]?a[i]-b[i]:b[i]-a[i]; CHECK("uabd.16b",g,e,16);
    uint8_t g8[8]; vst1_u8(g8, vabd_u8(vget_low_u8(x),vget_low_u8(y))); CHECK("uabd.8b",g8,e,8);
    uint16_t gh[8], eh[8]; vst1q_u16(gh, vabdl_u8(vget_low_u8(x),vget_low_u8(y))); for(int i=0;i<8;i++) eh[i]=e[i]; CHECK("uabdl.8h",gh,eh,16);
    uint16x8_t p=vld1q_u16((uint16_t*)a), q=vld1q_u16((uint16_t*)b); uint16_t g16[8], e16[8]; vst1q_u16(g16, vabdq_u16(p,q)); for(int i=0;i<8;i++){uint16_t u=((uint16_t*)a)[i], v=((uint16_t*)b)[i]; e16[i]=u>v?u-v:v-u;} CHECK("uabd.8h",g16,e16,16);
    int32x4_t s1=vld1q_s32((int32_t*)a), s2=vld1q_s32((int32_t*)b); int32_t gs[4], es[4]; vst1q_s32(gs, vabdq_s32(s1,s2)); for(int i=0;i<4;i++){int64_t d=(int64_t)((int32_t*)a)[i]-((int32_t*)b)[i]; es[i]=(int32_t)(d<0?-d:d);} CHECK("sabd.4s",gs,es,16); }
  // uhadd
  { uint8_t g[16], e[16]; vst1q_u8(g, vhaddq_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<16;i++) e[i]=(a[i]+b[i])>>1; CHECK("uhadd.16b",g,e,16);
    vst1_u8(g, vhadd_u8(vld1_u8(a), vld1_u8(b))); CHECK("uhadd.8b",g,e,8); }
  // bsl / bif / bit
  { uint8_t g[16], e[16]; uint8x16_t m=vld1q_u8(c); vst1q_u8(g, vbslq_u8(m, vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<16;i++) e[i]=(c[i]&a[i])|(~c[i]&b[i]); CHECK("bsl.16b",g,e,16);
    uint8x8_t r; uint8x8_t d=vld1_u8(a), n=vld1_u8(b), mm=vld1_u8(c);
    __asm__("mov %0.8b, %1.8b\n bif %0.8b, %2.8b, %3.8b" : "=&w"(r) : "w"(d), "w"(n), "w"(mm)); vst1_u8(g, r); for(int i=0;i<8;i++) e[i]=(a[i]&c[i])|(b[i]&~c[i]); CHECK("bif.8b",g,e,8);
    __asm__("mov %0.8b, %1.8b\n bit %0.8b, %2.8b, %3.8b" : "=&w"(r) : "w"(d), "w"(n), "w"(mm)); vst1_u8(g, r); for(int i=0;i<8;i++) e[i]=(a[i]&~c[i])|(b[i]&c[i]); CHECK("bit.8b",g,e,8);
    uint8x16_t rq, dq=vld1q_u8(a), nq=vld1q_u8(b);
    __asm__("mov %0.16b, %1.16b\n bif %0.16b, %2.16b, %3.16b" : "=&w"(rq) : "w"(dq), "w"(nq), "w"(m)); vst1q_u8(g, rq); for(int i=0;i<16;i++) e[i]=(a[i]&c[i])|(b[i]&~c[i]); CHECK("bif.16b",g,e,16); }
  // sri / sli
  { uint8_t g[16], e[16]; vst1q_u8(g, vsriq_n_u8(vld1q_u8(a), vld1q_u8(b), 3)); for(int i=0;i<16;i++) e[i]=(a[i]&0xe0)|(b[i]>>3); CHECK("sri.16b #3",g,e,16);
    vst1q_u8(g, vsliq_n_u8(vld1q_u8(a), vld1q_u8(b), 3)); for(int i=0;i<16;i++) e[i]=(uint8_t)((a[i]&0x07)|(b[i]<<3)); CHECK("sli.16b #3",g,e,16);
    vst1_u8(g, vsri_n_u8(vld1_u8(a), vld1_u8(b), 5)); for(int i=0;i<8;i++) e[i]=(a[i]&0xf8)|(b[i]>>5); CHECK("sri.8b #5",g,e,8); }
  // uaddlp / uadalp
  { uint16_t g[8], e[8]; vst1q_u16(g, vpaddlq_u8(vld1q_u8(a))); for(int i=0;i<8;i++) e[i]=a[2*i]+a[2*i+1]; CHECK("uaddlp.8h",g,e,16);
    uint16x8_t acc=vld1q_u16((uint16_t*)c); vst1q_u16(g, vpadalq_u8(acc, vld1q_u8(a))); for(int i=0;i<8;i++) e[i]=(uint16_t)(((uint16_t*)c)[i]+a[2*i]+a[2*i+1]); CHECK("uadalp.8h",g,e,16);
    uint32_t g4[4], e4[4]; vst1q_u32(g4, vpadalq_u16(vld1q_u32((uint32_t*)c), vld1q_u16((uint16_t*)a))); for(int i=0;i<4;i++) e4[i]=((uint32_t*)c)[i]+((uint16_t*)a)[2*i]+((uint16_t*)a)[2*i+1]; CHECK("uadalp.4s",g4,e4,16); }
  // ld3/st3/ld4/st4
  { uint8_t g[64], e[64]; uint8x16x3_t t3=vld3q_u8(a); vst1q_u8(g, t3.val[0]); vst1q_u8(g+16, t3.val[1]); vst1q_u8(g+32, t3.val[2]); for(int k=0;k<3;k++) for(int i=0;i<16;i++) e[k*16+i]=a[3*i+k]; CHECK("ld3.16b",g,e,48);
    vst3q_u8(g, t3); CHECK("st3.16b",g,a,48);
    uint8x8x4_t t4=vld4_u8(a); vst1_u8(g,t4.val[0]); vst1_u8(g+8,t4.val[1]); vst1_u8(g+16,t4.val[2]); vst1_u8(g+24,t4.val[3]); for(int k=0;k<4;k++) for(int i=0;i<8;i++) e[k*8+i]=a[4*i+k]; CHECK("ld4.8b",g,e,32);
    vst4_u8(g, t4); CHECK("st4.8b",g,a,32);
    uint8x16x4_t q4=vld4q_u8(a); vst4q_u8(g,q4); CHECK("ld4/st4.16b",g,a,64);
    uint8x8x3_t d3=vld3_u8(a); vst3_u8(g,d3); CHECK("ld3/st3.8b",g,a,24);
    uint8x16x2_t q2=vld2q_u8(a); vst1q_u8(g,q2.val[0]); vst1q_u8(g+16,q2.val[1]); for(int k=0;k<2;k++) for(int i=0;i<16;i++) e[k*16+i]=a[2*i+k]; CHECK("ld2.16b",g,e,32); }
  // tbl
  { uint8_t idx[16]; for(int i=0;i<16;i++) idx[i]=(uint8_t)((i*5)%20); uint8_t g[16], e[16]; vst1q_u8(g, vqtbl1q_u8(vld1q_u8(a), vld1q_u8(idx))); for(int i=0;i<16;i++) e[i]= idx[i]<16 ? a[idx[i]] : 0; CHECK("tbl.16b",g,e,16); }
  // fneg.8h
  { uint16_t h[8]={0x3c00,0xbc00,0x0001,0x7c00,0x8000,0x1234,0xffff,0}, g[8], e[8]; float16x8_t v=vld1q_f16((__fp16*)h); vst1q_f16((__fp16*)g, vnegq_f16(v)); for(int i=0;i<8;i++) e[i]=h[i]^0x8000; CHECK("fneg.8h",g,e,16); }
  // ld1r.2s, st1.s lane, umov.b, ext, rev32.4h, shrn, usra
  { uint32_t g[4], e[4]; vst1_u32(g, vld1_dup_u32((uint32_t*)a)); e[0]=e[1]=((uint32_t*)a)[0]; CHECK("ld1r.2s",g,e,8);
    uint8_t g8[16], e8[16]; vst1q_u8(g8, vextq_u8(vld1q_u8(a), vld1q_u8(b), 5)); for(int i=0;i<16;i++) e8[i]= i+5<16? a[i+5]: b[i+5-16]; CHECK("ext.16b #5",g8,e8,16);
    uint16_t g16[4], e16[4]; vst1_u16(g16, vrev32_u16(vld1_u16((uint16_t*)a))); for(int i=0;i<4;i++) e16[i]=((uint16_t*)a)[i^1]; CHECK("rev32.4h",g16,e16,8);
    vst1_u16(g16, vshrn_n_u32(vld1q_u32((uint32_t*)a), 7)); for(int i=0;i<4;i++) e16[i]=(uint16_t)(((uint32_t*)a)[i]>>7); CHECK("shrn.4h #7",g16,e16,8);
    vst1q_u8(g8, vsraq_n_u8(vld1q_u8(a), vld1q_u8(b), 2)); for(int i=0;i<16;i++) e8[i]=(uint8_t)(a[i]+(b[i]>>2)); CHECK("usra.16b #2",g8,e8,16);
    vst1_u8(g8, vsra_n_u8(vld1_u8(a), vld1_u8(b), 6)); for(int i=0;i<8;i++) e8[i]=(uint8_t)(a[i]+(b[i]>>6)); CHECK("usra.8b #6",g8,e8,8);
    uint32_t g32[4], e32[4]; vst1q_u32(g32, vsraq_n_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b), 9)); for(int i=0;i<4;i++) e32[i]=((uint32_t*)a)[i]+(((uint32_t*)b)[i]>>9); CHECK("usra.4s #9",g32,e32,16);
    vst1q_u16((uint16_t*)g8, vaddw_u8(vld1q_u16((uint16_t*)c), vld1_u8(a))); for(int i=0;i<8;i++) ((uint16_t*)e8)[i]=(uint16_t)(((uint16_t*)c)[i]+a[i]); CHECK("uaddw.8h",g8,e8,16);
    vst1q_u16((uint16_t*)g8, vaddw_high_u8(vld1q_u16((uint16_t*)c), vld1q_u8(a))); for(int i=0;i<8;i++) ((uint16_t*)e8)[i]=(uint16_t)(((uint16_t*)c)[i]+a[8+i]); CHECK("uaddw2.8h",g8,e8,16);
    vst1q_u16((uint16_t*)g8, vaddl_u8(vld1_u8(a), vld1_u8(b))); for(int i=0;i<8;i++) ((uint16_t*)e8)[i]=(uint16_t)(a[i]+b[i]); CHECK("uaddl.8h",g8,e8,16);
    vst1q_u32(g32, vmlal_u16(vld1q_u32((uint32_t*)c), vld1_u16((uint16_t*)a), vld1_u16((uint16_t*)b))); for(int i=0;i<4;i++) e32[i]=((uint32_t*)c)[i]+(uint32_t)((uint16_t*)a)[i]*((uint16_t*)b)[i]; CHECK("umlal.4s",g32,e32,16);
    vst1q_u32(g32, vminq_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); for(int i=0;i<4;i++){uint32_t u=((uint32_t*)a)[i],v=((uint32_t*)b)[i]; e32[i]=u<v?u:v;} CHECK("umin.4s",g32,e32,16);
    vst1q_u32(g32, vcgtq_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); for(int i=0;i<4;i++) e32[i]=((uint32_t*)a)[i]>((uint32_t*)b)[i]?~0u:0; CHECK("cmhi.4s",g32,e32,16);
    vst1q_u16((uint16_t*)g8, vcgtq_u16(vld1q_u16((uint16_t*)a), vld1q_u16((uint16_t*)b))); for(int i=0;i<8;i++) ((uint16_t*)e8)[i]=((uint16_t*)a)[i]>((uint16_t*)b)[i]?0xffff:0; CHECK("cmhi.8h",g8,e8,16);
    uint64_t g64[2], e64[2]; vst1q_u64(g64, vmull_u32(vld1_u32((uint32_t*)a), vld1_u32((uint32_t*)b))); for(int i=0;i<2;i++) e64[i]=(uint64_t)((uint32_t*)a)[i]*((uint32_t*)b)[i]; CHECK("umull.2d",g64,e64,16);
    vst1q_u64(g64, vmull_high_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); for(int i=0;i<2;i++) e64[i]=(uint64_t)((uint32_t*)a)[2+i]*((uint32_t*)b)[2+i]; CHECK("umull2.2d",g64,e64,16);
    vst1q_u32(g32, vuzp2q_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); e32[0]=((uint32_t*)a)[1]; e32[1]=((uint32_t*)a)[3]; e32[2]=((uint32_t*)b)[1]; e32[3]=((uint32_t*)b)[3]; CHECK("uzp2.4s",g32,e32,16);
    vst1q_u8(g8, vuzp1q_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<8;i++){e8[i]=a[2*i]; e8[8+i]=b[2*i];} CHECK("uzp1.16b",g8,e8,16);
    vst1q_u32(g32, vmlaq_u32(vld1q_u32((uint32_t*)c), vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); for(int i=0;i<4;i++) e32[i]=((uint32_t*)c)[i]+((uint32_t*)a)[i]*((uint32_t*)b)[i]; CHECK("mla.4s",g32,e32,16);
    vst1q_u16((uint16_t*)g8, vbicq_u16(vld1q_u16((uint16_t*)a), vdupq_n_u16(0x00ff))); for(int i=0;i<8;i++) ((uint16_t*)e8)[i]=((uint16_t*)a)[i]&0xff00; CHECK("bic.8h",g8,e8,16);
    vst1_u32(g32, vpadd_u32(vld1_u32((uint32_t*)a), vld1_u32((uint32_t*)b))); e32[0]=((uint32_t*)a)[0]+((uint32_t*)a)[1]; e32[1]=((uint32_t*)b)[0]+((uint32_t*)b)[1]; CHECK("addp.2s",g32,e32,8);
    vst1q_u32(g32, vpaddq_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); e32[0]=((uint32_t*)a)[0]+((uint32_t*)a)[1]; e32[1]=((uint32_t*)a)[2]+((uint32_t*)a)[3]; e32[2]=((uint32_t*)b)[0]+((uint32_t*)b)[1]; e32[3]=((uint32_t*)b)[2]+((uint32_t*)b)[3]; CHECK("addp.4s",g32,e32,16);
  }
}
static void part2(void) {
  uint8_t a[64], b[64], c[64]; for (int i=0;i<64;i++){ a[i]=(uint8_t)(i*37+11); b[i]=(uint8_t)(i*91+200); c[i]=(uint8_t)(i*13+7);} 
  int8_t sh[16] = {0,1,7,8,9,-1,-7,-8,-9,127,-128,3,-3,15,-15,64};
  // ushl 16b/8h/4s/2d, sshl
  { uint8_t g[16], e[16]; vst1q_u8(g, vshlq_u8(vld1q_u8(a), vld1q_s8(sh))); for(int i=0;i<16;i++) e[i]=(uint8_t)ushl_ref(a[i], sh[i], 8); CHECK("ushl.16b",g,e,16);
    uint16_t g16[8], e16[8]; int16_t s16[8]; for(int i=0;i<8;i++) s16[i]=(int16_t)(int8_t)sh[i*2+1] | (int16_t)0x7f00; // low byte is the shift
    vst1q_u16(g16, vshlq_u16(vld1q_u16((uint16_t*)a), vld1q_s16(s16))); for(int i=0;i<8;i++) e16[i]=(uint16_t)ushl_ref(((uint16_t*)a)[i], (int8_t)(s16[i]&0xff), 16); CHECK("ushl.8h",g16,e16,16);
    uint32_t g32[4], e32[4]; int32_t s32[4]={-31,31,-32,5}; vst1q_u32(g32, vshlq_u32(vld1q_u32((uint32_t*)a), vld1q_s32(s32))); for(int i=0;i<4;i++) e32[i]=(uint32_t)ushl_ref(((uint32_t*)a)[i], (int8_t)s32[i], 32); CHECK("ushl.4s",g32,e32,16);
    uint64_t g64[2], e64[2]; int64_t s64[2]={-63,0x100000000ll|7}; vst1q_u64(g64, vshlq_u64(vld1q_u64((uint64_t*)a), vld1q_s64(s64))); for(int i=0;i<2;i++) e64[i]=ushl_ref(((uint64_t*)a)[i], (int8_t)s64[i], 64); CHECK("ushl.2d",g64,e64,16);
    int8_t gs[16], es[16]; vst1q_s8(gs, vshlq_s8(vld1q_s8((int8_t*)b), vld1q_s8(sh))); for(int i=0;i<16;i++) es[i]=(int8_t)sshl_ref((int8_t)b[i], sh[i], 8); CHECK("sshl.16b",gs,es,16); }
  // saturating narrow
  { uint8_t g[16], e[16]; uint16_t src[8]={0,1,255,256,0x7fff,0x8000,0xffff,128}; vst1_u8(g, vqmovn_u16(vld1q_u16(src))); for(int i=0;i<8;i++) e[i]= src[i]>255?255:src[i]; CHECK("uqxtn.8b",g,e,8);
    vst1q_u8(g, vqmovn_high_u16(vld1_u8(a), vld1q_u16(src))); for(int i=0;i<8;i++){e[i]=a[i]; e[8+i]=src[i]>255?255:src[i];} CHECK("uqxtn2.16b",g,e,16);
    int16_t ss[8]={-1,0,255,256,-32768,32767,100,-100}; vst1_u8(g, vqmovun_s16(vld1q_s16(ss))); for(int i=0;i<8;i++) e[i]= ss[i]<0?0: ss[i]>255?255:ss[i]; CHECK("sqxtun.8b",g,e,8);
    int64_t s2[2]={-5, 0x4000000000000001ll}; uint64_t g64[2], e64[2]; vst1q_u64(g64, vqshluq_n_s64(vld1q_s64(s2), 2)); e64[0]=0; e64[1]=0x0000000000000004ull|0; { unsigned __int128 t=(unsigned __int128)(uint64_t)s2[1]<<2; e64[1]= (t>>64)? ~0ull : (uint64_t)t; } CHECK("sqshlu.2d #2",g64,e64,16); }
  // saturating add/sub
  { uint8_t g[16], e[16]; vst1q_u8(g, vqsubq_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<16;i++) e[i]= a[i]>b[i]?a[i]-b[i]:0; CHECK("uqsub.16b",g,e,16);
    vst1q_u8(g, vqaddq_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<16;i++){int t=a[i]+b[i]; e[i]= t>255?255:t;} CHECK("uqadd.16b",g,e,16);
    uint16_t g16[8], e16[8]; vst1q_u16(g16, vqsubq_u16(vld1q_u16((uint16_t*)a), vld1q_u16((uint16_t*)b))); for(int i=0;i<8;i++){uint16_t u=((uint16_t*)a)[i], v=((uint16_t*)b)[i]; e16[i]=u>v?u-v:0;} CHECK("uqsub.8h",g16,e16,16);
    int16_t gs[8], es[8]; vst1q_s16(gs, vqaddq_s16(vld1q_s16((int16_t*)a), vld1q_s16((int16_t*)b))); for(int i=0;i<8;i++){int t=((int16_t*)a)[i]+((int16_t*)b)[i]; es[i]=t>32767?32767:t<-32768?-32768:t;} CHECK("sqadd.8h",gs,es,16); }
  // tbx, tbl out of range
  { uint8_t idx[16]; for(int i=0;i<16;i++) idx[i]=(uint8_t)(i*7%40); uint8_t g[16], e[16]; vst1q_u8(g, vqtbx1q_u8(vld1q_u8(c), vld1q_u8(a), vld1q_u8(idx))); for(int i=0;i<16;i++) e[i]= idx[i]<16? a[idx[i]] : c[i]; CHECK("tbx.16b",g,e,16);
    uint8x16x2_t t2={{vld1q_u8(a),vld1q_u8(b)}}; vst1q_u8(g, vqtbl2q_u8(t2, vld1q_u8(idx))); for(int i=0;i<16;i++) e[i]= idx[i]<16? a[idx[i]] : idx[i]<32? b[idx[i]-16] : 0; CHECK("tbl2.16b",g,e,16); }
  // pmull
  { uint64_t x=0x87654321fedcba98ull, y=0x0123456789abcdefull; poly128_t p=vmull_p64(x,y); unsigned __int128 e=0; for(int i=0;i<64;i++) if((y>>i)&1) e^=(unsigned __int128)x<<i; CHECK("pmull.1q",&p,&e,16);
    poly64x2_t X=vcombine_p64(vcreate_p64(1),vcreate_p64(x)), Y=vcombine_p64(vcreate_p64(2),vcreate_p64(y)); poly128_t p2=vmull_high_p64(X,Y); CHECK("pmull2.1q",&p2,&e,16); }
  // cnt, addv, uaddlv, umaxv, addp
  { uint8_t g[16], e[16]; vst1_u8(g, vcnt_u8(vld1_u8(a))); for(int i=0;i<8;i++) e[i]=(uint8_t)__builtin_popcount(a[i]); CHECK("cnt.8b",g,e,8);
    uint8_t s=vaddv_u8(vld1_u8(a)), es=0; for(int i=0;i<8;i++) es+=a[i]; CHECK("addv.8b",&s,&es,1);
    uint16_t s16=vaddvq_u16(vld1q_u16((uint16_t*)a)), es16=0; for(int i=0;i<8;i++) es16+=((uint16_t*)a)[i]; CHECK("addv.8h",&s16,&es16,2);
    uint32_t s32=vaddvq_u32(vld1q_u32((uint32_t*)a)), es32=0; for(int i=0;i<4;i++) es32+=((uint32_t*)a)[i]; CHECK("addv.4s",&s32,&es32,4);
    uint16_t l=vaddlv_u8(vld1_u8(a)), el=0; for(int i=0;i<8;i++) el+=a[i]; CHECK("uaddlv.8b",&l,&el,2);
    uint32_t mx=vmaxvq_u32(vld1q_u32((uint32_t*)b)), emx=0; for(int i=0;i<4;i++) if(((uint32_t*)b)[i]>emx) emx=((uint32_t*)b)[i]; CHECK("umaxv.4s",&mx,&emx,4);
    uint16_t mh=vmaxv_u16(vld1_u16((uint16_t*)b)), emh=0; for(int i=0;i<4;i++) if(((uint16_t*)b)[i]>emh) emh=((uint16_t*)b)[i]; CHECK("umaxv.4h",&mh,&emh,2);
    uint8_t av=vaddvq_u8(vld1q_u8(a)), eav=0; for(int i=0;i<16;i++) eav+=a[i]; CHECK("addv.16b",&av,&eav,1);
    uint64_t g64[2], e64[2]; vst1q_u64(g64, vpaddq_u64(vld1q_u64((uint64_t*)a), vld1q_u64((uint64_t*)b))); e64[0]=((uint64_t*)a)[0]+((uint64_t*)a)[1]; e64[1]=((uint64_t*)b)[0]+((uint64_t*)b)[1]; CHECK("addp.2d",g64,e64,16);
    vst1q_u8(g, vpaddq_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<8;i++){e[i]=a[2*i]+a[2*i+1]; e[8+i]=b[2*i]+b[2*i+1];} CHECK("addp.16b",g,e,16);
    uint32_t g32[4], e32[4]; vst1q_u32(g32, vpmaxq_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); for(int i=0;i<2;i++){uint32_t*A=(uint32_t*)a,*B=(uint32_t*)b; e32[i]=A[2*i]>A[2*i+1]?A[2*i]:A[2*i+1]; e32[2+i]=B[2*i]>B[2*i+1]?B[2*i]:B[2*i+1];} CHECK("umaxp.4s",g32,e32,16);
    vst1q_u32(g32, vpminq_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); for(int i=0;i<2;i++){uint32_t*A=(uint32_t*)a,*B=(uint32_t*)b; e32[i]=A[2*i]<A[2*i+1]?A[2*i]:A[2*i+1]; e32[2+i]=B[2*i]<B[2*i+1]?B[2*i]:B[2*i+1];} CHECK("uminp.4s",g32,e32,16);
    int16_t gs[8], es2[8]; vst1q_s16(gs, vpminq_s16(vld1q_s16((int16_t*)a), vld1q_s16((int16_t*)b))); for(int i=0;i<4;i++){int16_t*A=(int16_t*)a,*B=(int16_t*)b; es2[i]=A[2*i]<A[2*i+1]?A[2*i]:A[2*i+1]; es2[4+i]=B[2*i]<B[2*i+1]?B[2*i]:B[2*i+1];} CHECK("sminp.8h",gs,es2,16); }
  // float forms
  { float f[8]={1.5f,-2.5f,NAN,-0.0f,3.25f,1e30f,-1e-30f,7.0f}, f2[8]={1.5f,2.5f,NAN,0.0f,-3.25f,1e30f,1e-30f,6.0f}; uint32_t g[4], e[4];
    vst1q_u32(g, vceqq_f32(vld1q_f32(f), vld1q_f32(f2))); for(int i=0;i<4;i++) e[i]= f[i]==f2[i]?~0u:0; CHECK("fcmeq.4s",g,e,16);
    vst1q_u32(g, vcgeq_f32(vld1q_f32(f+4), vld1q_f32(f2+4))); for(int i=0;i<4;i++) e[i]= f[4+i]>=f2[4+i]?~0u:0; CHECK("fcmge.4s",g,e,16);
    float gf[4], ef[4]; vst1q_f32(gf, vrndmq_f32(vld1q_f32(f))); for(int i=0;i<4;i++) ef[i]=floorf(f[i]); CHECK("frintm.4s",gf,ef,16);
    vst1q_f32(gf, vpaddq_f32(vld1q_f32(f+4), vld1q_f32(f2+4))); ef[0]=f[4]+f[5]; ef[1]=f[6]+f[7]; ef[2]=f2[4]+f2[5]; ef[3]=f2[6]+f2[7]; CHECK("faddp.4s",gf,ef,16);
    vst1q_f32(gf, vmaxq_f32(vld1q_f32(f+4), vld1q_f32(f2+4))); for(int i=0;i<4;i++) ef[i]=f[4+i]>f2[4+i]?f[4+i]:f2[4+i]; CHECK("fmax.4s",gf,ef,16);
    vst1q_f32(gf, vsqrtq_f32(vld1q_f32(f2+4))); for(int i=0;i<4;i++) ef[i]=sqrtf(f2[4+i]); CHECK("fsqrt.4s",gf,ef,16);
    __fp16 h1[4]={1.0,-2.0,0.5,3.0}, h2[4]={2.0,-3.0,0.25,3.0}; uint16_t nanb=0x7e00; memcpy(&h2[2],&nanb,2); __fp16 gh[4], eh[4]={2.0,-2.0,0.5,3.0}; vst1_f16(gh, vmaxnm_f16(vld1_f16(h1), vld1_f16(h2))); CHECK("fmaxnm.4h",gh,eh,8); }
  // cmtst, abs, orn, sshr, trn/zip, smov
  { uint32_t g[4], e[4]; vst1q_u32(g, vtstq_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)c))); for(int i=0;i<4;i++) e[i]=(((uint32_t*)a)[i]&((uint32_t*)c)[i])?~0u:0; CHECK("cmtst.4s",g,e,16);
    int8_t gs[16], es[16]; vst1q_s8(gs, vabsq_s8(vld1q_s8((int8_t*)b))); for(int i=0;i<16;i++){int8_t v=(int8_t)b[i]; es[i]=(int8_t)(v<0?-v:v);} CHECK("abs.16b",gs,es,16);
    uint8_t gu[16], eu[16]; vst1q_u8(gu, vornq_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<16;i++) eu[i]=a[i]|~b[i]; CHECK("orn.16b",gu,eu,16);
    vst1q_s8(gs, vshrq_n_s8(vld1q_s8((int8_t*)b), 7)); for(int i=0;i<16;i++) es[i]=(int8_t)b[i]>>7; CHECK("sshr.16b #7",gs,es,16);
    vst1q_u32(g, vtrn2q_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); {uint32_t*A=(uint32_t*)a,*B=(uint32_t*)b; e[0]=A[1]; e[1]=B[1]; e[2]=A[3]; e[3]=B[3];} CHECK("trn2.4s",g,e,16);
    vst1q_u32(g, vzip2q_u32(vld1q_u32((uint32_t*)a), vld1q_u32((uint32_t*)b))); {uint32_t*A=(uint32_t*)a,*B=(uint32_t*)b; e[0]=A[2]; e[1]=B[2]; e[2]=A[3]; e[3]=B[3];} CHECK("zip2.4s",g,e,16);
    vst1q_u8(gu, vtrn2q_u8(vld1q_u8(a), vld1q_u8(b))); for(int i=0;i<8;i++){eu[2*i]=a[2*i+1]; eu[2*i+1]=b[2*i+1];} CHECK("trn2.16b",gu,eu,16);
    int32_t sm=vgetq_lane_s16(vld1q_s16((int16_t*)b),3); int32_t esm=((int16_t*)b)[3]; CHECK("smov.h",&sm,&esm,4);
    int64_t sm2; __asm__("smov %0, %1.s[1]" : "=r"(sm2) : "w"(vld1q_s32((int32_t*)b))); int64_t esm2=((int32_t*)b)[1]; CHECK("smov.s",&sm2,&esm2,8);
    uint32_t r4[4], er4[4]; vst1q_u32(r4, vrev64q_u32(vld1q_u32((uint32_t*)a))); {uint32_t*A=(uint32_t*)a; er4[0]=A[1]; er4[1]=A[0]; er4[2]=A[3]; er4[3]=A[2];} CHECK("rev64.4s",r4,er4,16); }
  // bc.cond (hinted conditional branch)
  { int r=0; __asm__ volatile("cmp %w1, #5\n .inst 0x54000078\n mov %w0, #1\n b 2f\n mov %w0, #2\n2:" : "=&r"(r) : "r"(7) : "cc"); int er=2; CHECK("bc.hi",&r,&er,4); }
}
int main(void) {
  part1(); part2();
  printf("%s (%d failures)\n", fails ? "FAILED" : "all passed", fails);
  return fails != 0;
}
#pragma clang attribute pop
