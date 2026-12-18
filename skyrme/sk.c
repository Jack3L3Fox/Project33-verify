// Skyrme arrested Newton flow, energy from one-sided differences averaged over 8 orientations (no sawtooth null mode).
// Skyrme units: e = sum_i G_ii + 0.5*(tr^2 - sum G_ij^2) + 2 m^2 (1 - phi0). Fixed vacuum outside the box.
// usage: sk in.bin out.bin N h m steps dt report
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static int N; static double h, m; static double KAP=0, Q0=0, Qlast=0; static int PW=1; static int PIN=-1; static double CEN=0;
#define PINZ(G) do{ if(PIN>=0){ int c_=(N-1)/2; size_t P_[2]={ID(c_,c_,c_-PIN),ID(c_,c_,c_+PIN)}; size_t V_=(size_t)N*N*N; for(int q_=0;q_<2;q_++) for(int a_=0;a_<4;a_++) (G)[a_*V_+P_[q_]]=0; } }while(0)
#define ID(i,j,k) (((size_t)(i)*N+(j))*N+(k))
static inline double fget(const double *f, int a, int i, int j, int k){
  if(i<0||j<0||k<0||i>=N||j>=N||k>=N) return a==0?1.0:0.0;
  return f[(size_t)a*N*N*N+ID(i,j,k)];
}
// energy and gradient (gradient per point, i.e. dE/dphi / h^3); no atomics: P buffered on the extended grid
static double *Pb=NULL;
#define XID(i,j,k) ((((size_t)((i)+1))*(N+2)+((j)+1))*(N+2)+((k)+1))
static double eng(const double *f, double *g){
  size_t V=(size_t)N*N*N, X=(size_t)(N+2)*(N+2)*(N+2); double E=0;
  if(g){ memset(g,0,4*V*sizeof(double)); if(!Pb) Pb=malloc(12*X*sizeof(double)); }
  for(int s=0;s<8;s++){
    int sg[3]={(s&1)?1:-1,(s&2)?1:-1,(s&4)?1:-1};
    double Es=0;
    #pragma omp parallel for reduction(+:Es) collapse(2) schedule(static)
    for(int i=-1;i<=N;i++) for(int j=-1;j<=N;j++) for(int k=-1;k<=N;k++){
      double d[3][4];
      for(int a=0;a<4;a++){ double c=fget(f,a,i,j,k);
        d[0][a]=sg[0]*(fget(f,a,i+sg[0],j,k)-c)/h; d[1][a]=sg[1]*(fget(f,a,i,j+sg[1],k)-c)/h; d[2][a]=sg[2]*(fget(f,a,i,j,k+sg[2])-c)/h; }
      double G[3][3]; for(int q=0;q<3;q++) for(int r=0;r<3;r++){ double t=0; for(int a=0;a<4;a++) t+=d[q][a]*d[r][a]; G[q][r]=t; }
      double tr=G[0][0]+G[1][1]+G[2][2], s2=0; for(int q=0;q<3;q++) for(int r=0;r<3;r++) s2+=G[q][r]*G[q][r];
      Es+= tr+0.5*(tr*tr-s2);
      if(g){ size_t xi=XID(i,j,k);
        for(int q=0;q<3;q++) for(int a=0;a<4;a++){ double t=2*d[q][a]+2*tr*d[q][a]; for(int r=0;r<3;r++) t-=2*G[q][r]*d[r][a]; Pb[(size_t)(q*4+a)*X+xi]=t/8.0; } }
    }
    E+=Es/8.0;
    if(g){
      #pragma omp parallel for collapse(2) schedule(static)
      for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int k=0;k<N;k++){
        size_t y=ID(i,j,k), xi=XID(i,j,k);
        size_t xs[3]={XID(i-sg[0],j,k),XID(i,j-sg[1],k),XID(i,j,k-sg[2])};
        for(int a=0;a<4;a++){ double t=0;
          for(int q=0;q<3;q++) t+= sg[q]*(Pb[(size_t)(q*4+a)*X+xs[q]]-Pb[(size_t)(q*4+a)*X+xi])/h;
          g[(size_t)a*V+y]+=t; }
      }
    }
  }
  double Ep=0, Q=0;
  #pragma omp parallel for reduction(+:Ep,Q)
  for(size_t x=0;x<V;x++){ Ep+=2*m*m*(1-f[x]); if(g) g[x]+=-2*m*m;
    if(KAP>0){ int k=x%N, j=(x/N)%N; double y=(j-(N-1)/2.0)*h, z=(k-(N-1)/2.0)*h; Q+=(z*z-y*y)*pow(1-f[x],PW); } }
  Q*=h*h*h; Qlast=Q;
  double Ec=0;
  if(KAP>0 && CEN>0){
    double Ap=0,Bp=0,Am=0,Bm=0;
    #pragma omp parallel for reduction(+:Ap,Bp,Am,Bm)
    for(size_t x=0;x<V;x++){ int k=x%N; double z=(k-(N-1)/2.0)*h; double w=pow(1-f[x],PW); if(z>0){Ap+=z*w;Bp+=w;} else if(z<0){Am+=z*w;Bm+=w;} }
    double Zp=Ap/Bp, Zm=Am/Bm; Qlast=Zp-Zm; Ec=KAP*((Zp-CEN)*(Zp-CEN)+(Zm+CEN)*(Zm+CEN));
    if(g){
      #pragma omp parallel for
      for(size_t x=0;x<V;x++){ int k=x%N; double z=(k-(N-1)/2.0)*h; double dw=-PW*pow(1-f[x],PW-1);
        if(z>0) g[x]+=2*KAP*(Zp-CEN)*dw*(z-Zp)/Bp/(h*h*h); else if(z<0) g[x]+=2*KAP*(Zm+CEN)*dw*(z-Zm)/Bm/(h*h*h); } }
    return (E+Ep)*h*h*h + Ec; }
  if(KAP>0){ Ec=KAP*(Q-Q0)*(Q-Q0);
    if(g){
      #pragma omp parallel for
      for(size_t x=0;x<V;x++){ int k=x%N, j=(x/N)%N; double y=(j-(N-1)/2.0)*h, z=(k-(N-1)/2.0)*h; g[x]+=2*KAP*(Q-Q0)*(-(z*z-y*y))*PW*pow(1-f[x],PW-1); } } }
  return (E+Ep)*h*h*h + Ec;
}
static double bary(const double *f){
  size_t V=(size_t)N*N*N; double B=0;
  #pragma omp parallel for reduction(+:B) collapse(2)
  for(int i=2;i<N-2;i++) for(int j=2;j<N-2;j++) for(int k=2;k<N-2;k++){
    double M[4][4];
    for(int a=0;a<4;a++){ M[0][a]=f[(size_t)a*V+ID(i,j,k)];
      M[1][a]=(8*(f[(size_t)a*V+ID(i+1,j,k)]-f[(size_t)a*V+ID(i-1,j,k)])-(f[(size_t)a*V+ID(i+2,j,k)]-f[(size_t)a*V+ID(i-2,j,k)]))/(12*h);
      M[2][a]=(8*(f[(size_t)a*V+ID(i,j+1,k)]-f[(size_t)a*V+ID(i,j-1,k)])-(f[(size_t)a*V+ID(i,j+2,k)]-f[(size_t)a*V+ID(i,j-2,k)]))/(12*h);
      M[3][a]=(8*(f[(size_t)a*V+ID(i,j,k+1)]-f[(size_t)a*V+ID(i,j,k-1)])-(f[(size_t)a*V+ID(i,j,k+2)]-f[(size_t)a*V+ID(i,j,k-2)]))/(12*h); }
    // 4x4 determinant
    double det=0; int perm[24][4]; int np=0; int pidx[4]={0,1,2,3};
    (void)perm; (void)np; (void)pidx;
    double a0=M[0][0],a1=M[0][1],a2=M[0][2],a3=M[0][3];
    #define D3(r1,r2,r3,c1,c2,c3) (M[r1][c1]*(M[r2][c2]*M[r3][c3]-M[r2][c3]*M[r3][c2])-M[r1][c2]*(M[r2][c1]*M[r3][c3]-M[r2][c3]*M[r3][c1])+M[r1][c3]*(M[r2][c1]*M[r3][c2]-M[r2][c2]*M[r3][c1]))
    det=a0*D3(1,2,3,1,2,3)-a1*D3(1,2,3,0,2,3)+a2*D3(1,2,3,0,1,3)-a3*D3(1,2,3,0,1,2);
    B+=det;
  }
  return B*h*h*h/(2*M_PI*M_PI);
}
int main(int argc,char**argv){
  if(argc<9){fprintf(stderr,"usage\n");return 1;}
  N=atoi(argv[3]); h=atof(argv[4]); m=atof(argv[5]); int steps=atoi(argv[6]); double dt=atof(argv[7]); int rep=atoi(argv[8]); int grad=(argc>9)?atoi(argv[9]):0; if(argc>11){ KAP=atof(argv[10]); Q0=atof(argv[11]); } if(argc>12) PW=atoi(argv[12]); if(argc>13) PIN=atoi(argv[13]); if(argc>14) CEN=atof(argv[14]);
  size_t V=(size_t)N*N*N; double *f=malloc(4*V*8),*v=calloc(4*V,8),*g=malloc(4*V*8),*fo=malloc(4*V*8);
  FILE*fp=fopen(argv[1],"rb"); if(fread(f,8,4*V,fp)!=4*V){fprintf(stderr,"read\n");return 1;} fclose(fp);
  if(PIN>=0){ int c_=(N-1)/2; size_t P_[2]={ID(c_,c_,c_-PIN),ID(c_,c_,c_+PIN)}; for(int q_=0;q_<2;q_++){ f[P_[q_]]=-1; f[V+P_[q_]]=0; f[2*V+P_[q_]]=0; f[3*V+P_[q_]]=0; } }
  double E=eng(f,g); PINZ(g); if(steps<0){fp=fopen(argv[2],"wb"); fwrite(g,8,4*V,fp); fclose(fp); printf("grad dumped\n"); return 0;} printf("step 0 E %.6f B %.5f\n",E,bary(f)); fflush(stdout);
  int arrests=0;
  for(int st=1;st<=steps;st++){
    memcpy(fo,f,4*V*8);
    #pragma omp parallel for
    for(size_t x=0;x<V;x++){
      double gd=0; for(int a=0;a<4;a++) gd+=g[a*V+x]*f[a*V+x];
      double n2=0;
      for(int a=0;a<4;a++){ double gt=g[a*V+x]-gd*f[a*V+x]; if(grad) v[a*V+x]=-gt; else v[a*V+x]+=-dt*gt; }
      double vd=0; for(int a=0;a<4;a++) vd+=v[a*V+x]*f[a*V+x];
      for(int a=0;a<4;a++){ v[a*V+x]-=vd*f[a*V+x]; f[a*V+x]+=dt*v[a*V+x]; n2+=f[a*V+x]*f[a*V+x]; }
      n2=sqrt(n2); for(int a=0;a<4;a++) f[a*V+x]/=n2;
    }
    double En=eng(f,g); PINZ(g);
    if(!(En<E+1e-12)){ memset(v,0,4*V*8); arrests++; memcpy(f,fo,4*V*8); En=eng(f,g); PINZ(g); if(arrests%200==0){ dt*=0.7; } }
    E=En;
    if(st%rep==0){ printf("step %d E %.6f B %.5f arrests %d Q %.5f\n",st,E,bary(f),arrests,Qlast); fflush(stdout); }
  }
  fp=fopen(argv[2],"wb"); fwrite(f,8,4*V,fp); fclose(fp); return 0;
}
