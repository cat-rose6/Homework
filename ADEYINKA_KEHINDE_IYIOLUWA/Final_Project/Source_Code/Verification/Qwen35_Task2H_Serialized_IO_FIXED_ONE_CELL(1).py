#!/usr/bin/env python3
"""Task 2H — corrected RTL-coupled serial-input and output-read latency sensitivity.
Replays verified Task 2F source and inputs, compares with Task 2G timing results.
Arbitrary clock-cycle transfer assumptions, not DRAM timing or chip PPA.
"""
from __future__ import annotations
import base64, zlib, hashlib, io, json, zipfile, csv, re, math, sys, shutil, subprocess, traceback
from pathlib import Path

NAME='Qwen35_Task2H_Serialized_IO_Results.zip'
BASE=Path('/content') if Path('/content').is_dir() else Path.cwd()
WORK=BASE/'Qwen35_Task2H_Work'
OUT=BASE/'Qwen35_Task2H_Output'
RTL=['qwen35_gemv.v','qwen35_attention_matmul.v','qwen35_unified_top.v','qwen35_requant_dequant.v','qwen35_unified_top_quant.v']
SUFFIXES=['A','W','G','Q','K','P','V','QG','VG','QE','DE','CE']
RX=re.compile(r'^K(?P<K>\d+)_N(?P<N>\d+)_D(?P<D>\d+)_(?P<stress>normal|extreme)_W(?P<W>[48])_lanes(?P<lanes>[14])$')
EXPECTED_BLOB_SHA='0e7156ea6b1eb6fe98f8f5bb21ec036fbec8aa49d1710779316da3e25cc5ef57'
DATA_COMPRESSED_B85="""c-oY^V|X1<(=Hs_wr$(CZQD*7+fJIsjnT$wY+H@dIBnF}_)<LYbDDF$_iBIaYhP>s8LXMP@0nR!K^hnY1poj50)WakK-ZeoK;jb^000;|008XEua54fcFe5$=BBo8bZ+$;w)Qg;2v6Dij9=x}5gKHdE-IuPzDJfI00DvTa8Q<gh-s6Q!R0<(lFje->sVxegKOWd=#naRcsa`4a(*_NmQUPBbO;uk18;!1I)#vm2}^`l2-(`|ea{YJDQ1Yf<BZXjXhITe3G<yEGoB=vg%e_T3W==GMT*&Nfr~2;KDoCuPcu*>=UzN#VjYfdoIuKnD<3l+rW%bU4hUT?7M@HIjszl76fp@W1}c2QM`Ol<ZDI;aOFwZPtP3K@7&cQRNm2%r2GOx*h?2vxS*@HQhAFiHbb6M@$RoI~W>8V<yC4pY?B*E4B#%_|nr>HJxG{mJ9CAB6x`x0e#k(dPGu3z!eyGwL*A3DkM|gUR%p}CVJ(4khvJJs(ymk18`Xb0Bp}0ws+^~<LSZIwOQR#9r@0gn#FW)w9p{=8mHnLvO<1vTZ>zrf4Z;;z5M<#wCYaj@a&j=h=-ueQ*YVG2Pw+aQ$zFpvd(J<k&7*Bz5IpzA8uKLZ|FV;$lkk;vmDZh65LQ;N7Z9}$J?G1%V;Rf=PTHh!$;0C-ie`D7ZD~y%2&a8h~mg}l`-TnPjn+Q&hj^F(*)r~!O3J3?)e$N^2#ngVK(kSDH23mqP<=C20hR=XuQ&uTk%O@_-qoKsQMGoFxZ=-52d|T9|EhKQndCSh@J!IKno?KEX^EYI+kqnf`(vBY#3zV?QT+m2`1Vucc#)&Wc!x4GTs~B>ss<>%HEk{e@(HF13^qE?*ZI2DadTKxhuzv35*JPuWzU`#1@!-HGOfe8W81_BtXuAQ|b#wBXb9Wz%esIsJP}sF;=q#VQmsiJE-1T@nnh`ZcivG1>37*CzHHpSv%~+nKGX{UgBy|G&yDFBLjN0~<wG6wT>?+r0sS!X<uwfRLl+%fDVv=tEq5u94oXq7M6!)=nM05?2+8tSd#;{<7ngQ6n4Advbu@DAX3*oW?q7P#G;Mk+ayILR~-C&jp+v%kq!Yv-!)ttdD5lur?J_3Bj{(_lPI8IojNi1^a*i-13F_xWgK$b};`l|Y5ss(YOBn&HDT5Ylzj^SLEcu^(2CzV0eBdnpASQwIMH`Tst!azPMB{5W(b77yi6!EYbg-Qug%T>!q-gWk_@ABPM>a{jq#O4I+qT};<W1ZgPbv%1q9tU|i+u+Dj7&2~u)=^PK2yu^@o#$f`XDBwj1fvYRk`+vN-@tN09&C6;H8ECGrx8gitmg8bMwePqMMz7i$E=ttKV^%Da0Z-**xT3^>YI$sl8u~k7plDDLc$7N5$2b50W%2bz@4oC@K^^ZkL)WQ>~`OeADzT|wgwWVZpMi9V9m4>K%xyo(Zodh?8K6^69r|Eb`W%OG0`)N-u1j~JC1+mK^8}7z<Vy9Q64k#&o_{~C*yW7&wRfcx;G_^1DLU)hGPry_y{2f3And6X}ugUhXLP<$Qh`+n$U^sAW~3ZhRxkZeEorF0f1S$Diy502B)(8>vxM|?{hwCw3Nv?6AhKE_w8`i#RlhXmMsnxOA*A_4I^I+`Z>7lZz5ru?b_{dORyv|y@Z@)jRzgE#8<_plM;z}MrLCW<+$8e+IA1bD!A`1j*v!A>hcJrBchw|<`7)KIP7%tmk;c=o!Othf!LL16K7n$O&rOQM$*|5hwz0T9ioM+p-f*T>Ee-2sx!zuy^)E-=lX`V=ch3#nr=Jl={w(Rid|(QTwygs0=t@6xg$fu>8_zn&s`Nzm13`ojm9Ci^|6R@2D5wv9yeD|sGdY18^An-rdkQ5`b<p%jumsL&J3H9Q_YQlhI6bVD}^JN7En#~;sE^q+eX7vsQ%gH1j_(iUvgJYi!h`9;BtB-2{NV9RHAq4=b6uxEukpZOuEXV+)|~<*>&M_p}1|xykBgFqRuvy-^`!`HjvHaVyb`32^dGohd#yT?d#@rv7WHdk=xhNs&uNUT4?AEcCTV0Y0Dy<Qm4gPN=Hn&ld&CO=(+c=;wA8ghs;NmlP;OG4dR8f!ziP7nVeB;TQVyPi+vEQIXLl7pu23P;sbB<fvida35+@XYRdLjF^PSSc)^Es@)_P9Goo&W*)){`zq^UNL#tyi+so?+<vt;Lb(hk3x*o>i(~OGbvFA?1<+bn_J@k=LlYQ;ETsZFsGfpGbh}oWThGT<5A8pIWUbL}JJM#hf{zWGF@4WBx!Od?mYk8fw)@k&U4~`5E%v(**lWl1WlmnUj4E(rq$?Oe2+7{eBGd@Bq`~h&~^-EEzF97F<3IKrlUw|`oaWS=Xv9!0-w>5OJb+w^$`>658ewhv7`Ag1bD6iFklTop?`hsGE5p1ZDY%|#+L+2ofSe|VkQ(<^AZvK(`ms7$Bufib);7>P=_qd++w_hPDAoP1qE0sOmeJ`PoFSl+_zmlO4bccg=TGnA85>g-=jv5GyV6DZmX_9o4ED84uIWBN>1&+{2ZmKw}`(`TL99<m3@Zmi?O`sy6b;gE{q~vy4Nau|nJ~^Je-E7qg!3j)r;&^rd-5`tj3RVahhi)W%j2krQgA`)(ty3Ed(n&4^*b%Bl6-V)=F&{?gQ!b?`AMc^<CPB{*w~p^qH?`b%Qj|O1PWiz^nNB(p9eyqDE1sQhW4V;T#JU<G%%+GE<*?0-#P`Fy{IUb{2p=0~n%->|ZN@SaQYtmmKxE64fKITrb;(SrERfT0+a+$o`T){-7qj0{*a3j|p@7yoTHEv-O}&XY`8Kn?LtYzvGOypxVRj`-9B(0hh2#5;oUyn|sZ?e^d#W&<Dh75vluoz^BUuY=^11(TU3a}#w8N`E==1}@d&J^MIm(*@6RiW#EN_^j77MiDKs?`i=nF1gKwQi$jP}{5`1oX-l3YqHne}=ljyLBG?w)s3K07=DCs(WQxIGs|PoKtazZKpa+n-3}ST`mSlv;e)3@LeQgInUmkl3$`>jWoL#MHX~Vd<Kq?VM;h6N-9-jooA01JE5)_FCM!nSZ*PYLnHp71v5savgM|$Z?R{UK}?=r{yS1JdnT@i^E+{0K_u)!?NNWF2#Xcase*sHv!2d#ZN~R%W%oI+>sknlmj4Tnnx^?Nadk*BDGBYvi;Ywtnfx+*dkzIH$*E+6JLz09E+Pe2;27tFp)jy1dAJUN2Y+v0lYTx{EXSo)C~iT(9<kAX&At1n07}zh!AZovFL<y1}y;-K3w6<6E(JaIEM-)f;cx)L9*Y}LIYO=@tf%sfb@g{3xd)xC2Sa@7as_R<i}d#h(d?mdRP%%bb@SJIPsP%R_2IgxhQPahIrje9I9FSW~Dd`S!m-kyN0~6<3wa~HQS%-rQt1ZPp}_ez(q;VK1gdz#Z(Xb_Mxj<4X5eT-a(@AYF7e9tj^YX!L|e!$EQf*`8#iICmU;=8h~wi)^H;ifs|~<rvlWqHXpxzJbvhYIGqPiI&oxhx=KEsl3C-C&&?>%L>5gYNDd;w9eIMQ)Eey@Ai5-$t>@kAYo}X-ErdE`sA9@ZCbQPEk&2Own2s!Mv?#uzK)6MPqhK9k{W@Pj4A2B7fe?B%2z|B>%9mT{sD|w*REAO?RV3e|aQIK;M4^_N-)w;E4sHwFXZgsf62n(*eU5=Voo6|zs&U?$k{<p<5)#f}45*V!nKyDc^LFIegAAV>N)lH0mN^sSIlGKY$0IB&RI$P1X$4_HCfR7ez+G<;$csKmVHy6-$7u-R63puHcDjYaQSxds+Qh}J#Rkwff*MJ2<Ym=!_X|b$+qOlhT~ec$0FRVk>XgD4y(Q%C;&G^tGn_v3o>$>y1r;U~Mx}_@eusoSQg@mpESheYDIR~nKX=#M;0mWoa&hj_3A$Qz<q86uNd;x4T)!V4n6DCZLi6~b5EQu5983wO<}ymk8wv|kyg;v?zggDMy+YpMS#=?UpLajKyoekrO52=4D%`(83%2nwqEq|&Q+S(Ro1|zf&q`>6gOW+3V2~2|m{i-$v7drTA7QdavzrD~Gi|*xEt#jM1ug3HscNyujOChE>35OB?srxTati8Y%F4jYUv`8--Y#;Rj<S7?Hrw{9K;)zYYVT681lzHjdQ_E2K_6<U+^zRcey^Kv$K^Rw>WD*qP|lV6g-0)Lhs4iap%(2NdlPxSPJ%5?uh+LUtNsf+y=0o86WS;`m?OZK19fHxT@3hU9aO7NjPcCNRA7!~@5tV=TLXI6WM!LtJj-9TVH#;0y&*_F;i|`lxeF4Rk&F2(r}Pev+*Z6gRtqMKOR-KNe;#GnVKvVO(~ytRUBR*>M)g@*!Kwy>ZDO{yPUw-p@{u)Z$y32{t6saHd)&CBvG$=T2&6hDzsYW+Jb$RC@lqwloa#s@iB1#VBphy@9au%XLEQ~|e~L+(SM~A%wNy4@EXAJ=BDK&`RR0o*_}tj~9p!WS9r~YG)F_*hrUeQBFop;Kfbw4~a<#KGvotl)cd>W))pKpV(C%#guFWbrJnu2-H_P#J%aQdMku61StPQXfY{D@qy-~*8pOSO}?oWwHHPwu`kHAJPjM`2KMHApt+*%lRZ-Kzng*65?SWo~TvUu9ENE{PL6-k)Z9RY@#CFVhc9SLhFbHbD48lc%1GE7?$IJb#*J_DU{jz%$LchS!`bVw@dp%Bq^lcY{FgXo0Qpea@`*nR)*i>n{oFHEs(2zSHYj13&-J<eRWb9H9EuGycX8=eF-P<%k))&Jc?D2<0GUaC(ySq80h6XeW9i{^Ik7|A{C%H<p~?&PR(nxcDYJV~Nemn<NBvaWPcL<YMjz?H<H9`*DaxBh)EeIm+Q72LWow=R@R@Z#i~=c_aL%IA;EO#Elx`C{6>FBjX3UFY<}ujSf;cHhI#<1Z6hbj^+(0b=v%#8%+9*2d<uA@;juFEb!BM4-``cy0{X*;--VU|(n}WOyFJzwsNsC2<9u$laTYXqmj`Yk#&r?CxxN25TwS!;lW<@)yy#NeDOZYb`RM?p|y?=~)@T&78gT6Q6F<NN9z2?gHkAcw6u4t#qTkact!)Uc=H8MBsc-#e#Yg*nl|;Q$nuIaA`w)SO)4i3--yXU$btVX2}6<jKdOIZYea0ZOcZ>fz6g9!wiQuHNqR$5`2U-J!LzcC$n!5J+9ct+A^f*t(g&+`~l7)iG)#I43LJ2X5y?`DL@>@E~uD?Y}Q;*0+L-Yzh|}xk-Om#`4frefan0{TOtW@p2VRNK>G?loi{<1LD|q9`fJfXQds-fuFp<9c#3|x+tku$K;KkhslF&F-7;6N_=A6tA?7&C1s@n7t6c9^z7Po#-}y=mgoiI(6&l7Usd17*1Uqo<1sB1*`1pR0gO!^KOw8Ct4NH5NFFh~f(BJ7c`I`;FsDHme#T&>Tjr&cZA`2KE_`&lN<3c+PtnbNdxvDLA;T&lBO`K4k3fbb|v~6Y_b%!LS<i!4Wvy^jy?mk`smnX+GDLyx6eQbv7Dr^|Gds)MYs|7^NJ}H`Xvnv|zG&4I$?+j{4lVmEAjcY`WQ-fnZ&PaS>OmQO36*tWgOR1`um_D#yh=_J1>%hGh>9345T2#JFNrA;lGA|YCb*#H0K_0z10~sOefv-rZPZ+X4+>kT@t%X~4q<+uTB_ovAX-8_@qN}YjOI4)Dq(5XGu8>Nl#&&@*g-wmkmRPDhT4%#kuEbcbJ0@XJZfmSfGy36b3loo+v)o9}3^Y1MK#c*Jl0ulUOQy4AOto(K!$K!#PxWYT1aWm%Rwu)0G<D<-S02ICVb2A27t33Q#|lufkTd<f9*O0aV(8)=yDNz>5!9LFiwI&;*y<X?t;xcGk5_VPs~8JqJo2uJ2IWhX)2acqR|T`Y0kl$<uDk|O=`6Yk8qMS%?Z9bh3ug=c3t26j(W=I>>za|PWGO#Z0NI=`-7G`%MrB*QH-{*N;q8&GpR9$jAisdYJPO8}h+sGx0at8j7p9nYuWHt?3;-<>E5I@xh<C%`t#nke2Oq##jTOYEM5GGcnM&o~J3*FC(g9(<6$VU%F?!$?)I~izAu%(w;lYs$z-1kuBrabF`Czo?0)VdfJ@Y}%-WfGN_ES<in85mXwueOuEC+I&Fx40rtJ(NE*h0f13${fyzL+bP3KEGHI2?d_Hv0;nCE!P^S{I73ve7l#EYy|<=suT@57cTp7lHddQZ(+DV~d{v-Sn8va0=ln%izIj7GcYtns6N|)urT=q^Qkq_*1})h8Z8jCaEHnP`0vsP`tLpA1Ct8;s30~4xM9#*+2jQ)ZhRB82_!sPNt5ohITIcCcnPv+_F@3?Uxu(eD>5=!X!ac0XCR}Vr|o}8o}!%eM-s(N#v}?s)LTAt1X{><_X`EQQNA55Pq8Az0TgUh7UW*`ijr+R0A@`B#11rNS}TaV$$tTBdds|;G&LXxL{xA9}bcjcACp968WYGutNj@8IqQQFL(o-K?S>jB=X&TCKj47&AAYi&ZU3^Ft`;%@1zVOh!!1=q=fYNqYhbekC{BJwG=8U<HzX)4!ZM1Wa8P<{Ya3J`@3(<spZmkR21DX)ExO#OQ7eZ$$9<uVnGIQn1(>j#27FJd>OK43?H8M+NeB~qk@kBk0IrKYRJL)Rhh08n?OjV6BrT#WLDF2^-tAMzQA$rt5N76CQOm8$ZX8%dqi==+X;EY_Cv$_xlf`ZJvf9T6Q(CC_<VT(iEEm1gJmfs7Q{V&au?|8D^qYh6%sZX=th;PSPKgUS*ZjT`dtvhQDotySW5M3c~0=#&p|^A0|o^$lg=v<iOLHbYBFYutFVe=kgIUHkDuhPWTryz+>mI*-7DzVIFH%VG&^tM>KQ(P5`AX(;rV16E1IRn#;y9&+$Q;gUr4m=iPb|Gk4FM6*EMwC)~;Jx1VM+0^?|MRWNZn|CwvLw6XSif?0y1KUrv}m+x=cxXHuRY_IY*p5=)Ht2EdnDkL^-7w{!{9bdRK#h3-H*t-WP>$fPwbj8~&_9$}QeO65%gk6PGBhfA#{S@)@p<;_AE?O0k#X4#P#o%KLjx-q4TyzZ29=RhIX{hh}5O&kDtS^v!UpdZGQK+3Tq*)bF<N~OJEpUyu#jabkl<0Pr_9*DToi9J_hRVMAZ5O1>%=NMk;OFe2`X6;JW**4D^y2h?r-hC6E=dwFG=*8n0b#Hy-dItD2rjOqlC4K+~07!)b0Kocx@(canQ5}<N{nG5Bgm&DkBVbJ80;kUu9AVX+fCCSO8pUMLePhVQ08z`c6+%}+A?3cm<Zk_DB;6Sp%rnjT-CAnbv%8%7Oy(eZ<>4yeM5(qdFTK!YK%VAN6slEJB;PbYqTo&-Hd1P6gxB)jCU<O#n2)nKlA-}(k7l)3eWTDaa3$o^bmGJ9Llg5}9?2nzqF$AfpNO_7bkVzRDbtHWHKK{BcUdQPlIIV7ceWv9kYl&-4c(REYI)ycDb>hmi0T)<1!faD4LHd*$cT$j)L5To^6=TIMF|zij!T5puz%kysw<DHk9V9^@E*=F5IiZ?j@4!u_v?kv=$N1H5HrE{yS-{{XYDFJ+G^M<zLYf))j;51^<$+(Ui0y)y3Ao;zAwI9?wi&;pKk3ZW|x0wj;L54JMxuCwZJhd?wy`VyS|^tW84@tXF}Z~&A4XMd|1>&!s(;nKx^!2)0*D!7i`xts{FXYfGHL^Pe(;@WL*4H+c>`4tf_PuS!Gn+rF0c3)-3JMb?@cJJ?;(*Y+1K7#@?yU@GVBmv+X6x-Vb8pbM6rr`z&GRxQ!QQU7a%7d?vf5_xRMyCaz;Z_?FY0s=~p1LZ!I9xu5N&SRL&1@YxuSU6WoNU$f5#fnHc=Qu*+g)LlL3r#|VM&ry=S-5N>El;$+O%P-Z>Q%R;_(j7=f+OHX`H<hc-5Y~^Kwi8_dZZ&m0OWght3zgm*VIkF~;mZ;!O+^@|mdax=U|Lsm0m!{X9Yz4rHSNPfNG(r%!i@HYA|U59Rup-`v8iq{lt7#f@X0U%6lDRil8ZqQ{kBCYFyoFD1Wpj5$|afrL;p$%p74Yj3OI%U#HV@-u@O=lID`P?DSOcvAy97(5Tdz6zvL3L*QdW3c5`hq7o5s`%K=ywfqPiMm5ebtU{n%ElK>hC9A$8v1dM_pt5*=jB%Z^~pC<{!P2hke7JU*dq6ehTJP{Dz03jo0ik%K-Q_l(ueAK_M$gdN|w_$-TkZxbJJ*0EuIO8A#OiVrPC>^5N!m?FIdLzOxpB0aBG=R7#2xP=s$vSo~py=46x`~t=Cq4@bUxeu%QRHy&`!&4Ztsj#Kxr*TBaN|;{+YzoCon}&%NsV4oM$XK<^x6LGqTh;P26&kl59qK^M`;pRgmk^a)_e<=Ge*(rN{1rPIm5io7HNk4PV}sUuW?l|u<!;>Pg|TgjZ9!e!&yNHqeo9e|M2ImX|!j+KXbf<9<t@}1+z$Se&x7}k^ZYR|CQp-Zhe|>oR=FBpY?Nq91o!>nLkmC@Ucf9@7I2grq1|ey;s4E2QM9g5Q5y-P;f&wGqKhe1#+32saG@>4T`Yvcm&j<LBsYuJOpD-%-%T&Q)|pTj#WFD(PPf%l1K_CFPG&h(GT)Qj>)}e#j4kCf7~HfS)?21esb+HYh-!i%DBOpH4vf`Lz0o#!H(`}k#z#bgu5XJzhy7<NN3SK2Oq!L7Pu%g?1>j<TJQTl7{o`hNFNrcqSe%p6@zc>CSQ*zv2WNPPQI~>WK}IQi7`)THUggJcJ%h<Y{L!V#IFL{iQSs`TJRD}q4(`zU}tgx!aaH`!8}WdGiOdZ0%RJ@JM%ClogY)Ur#2?{-a*<IwMKZ>8pNQuNf}bs9(Y;~(X}Hjz8jXK;f7w6bYz1k2`i%!y<AzLRqRtI;#OXaFf}LSQZtrRie}mjTM(8fw~-Gfky2FT?;8co#2iiJAmDICI)|BzCpSyO=N!7lI*Eg#BPR7Ts8r*i8w8M7h-^|6*laYwAFoC4i4q#c0W7vmj>NRP>ICJFFyibl?95I8brYk{2Qcp+#pTSmkn?%dw{=djdzaU+gy?J>^SIxS=xiGESVMn2nSS_H47jU<cw;TyB0#0FiA)QlslDnRKAlITIkwd^wl2R&kFhps^HljD2xZbFvXwn2#*`7b8KsBHo`@nCNtQ63Nxng@6yOw$%7U`f2p!;yqo1lz5iO|11D1my`km+bXPb^aG1q>Q&MMpwr=CeCX2Th2?9hzl7HF;YSfZUwHu>f&D_3{8#5!2LCwq4Ln8t5GoE?N5JReB=^Kp1Y8Wm1q+mllSJd;}jkjKtFvdw3WN93cog{%6nzG=EnY*#M{^%{INToB7WgatP$PboPJs#Zt;4i=Cka8ZlZlp#B15h$*Vc}G~#BNf>x*GkX8*2@Q3+K|LJtp?BOHFK2b<J(`q@09KTs5!sLDQMvbb4oTTWBffEw-Iy5%#JTzfp9e_HH^S*ra#VU4hYKj8YYdsmylhp5W7C{BWhu}U~%4U8Re&MYg;aUQuk$8{cxyi=!AL1Gwqu=(NCq9trZuf@w3)E+feZA`_v>@8HEA992Zz8;;Rw&D(mAtQ@xJD6PnE==F$iieL-w7^E+uS>>Sn^p|=V7TOs5%etxq;Y1iH|$l$9;*Zcx+F@r2;6{9}n6&M-{;A+UNf3>){GQ78K$4>tmhR=a}CxObxWBHBR%Qn70VDbC=Jmgi5Me?mO99_nB;%x^669ts+al&17#Shw4_Kuu+mHLZWlG=t6p^z|8oAea}SM0bg#Ep5*>^bHZFe}R^)a+F5?QatzJ%-FvEm7{K8}bZ8XF#vE6AZFvP;bO86N?;BBl<p$6)2J`^sVaX_(pvI8Z{6o%=L*gaa?b=c;k)^5C8RhLx)6XC+r4QE^h_lfzmOM%G%fdR2SiJ#W-+CNx2n)Qw)u789pbyoNIAGp1Vc9MMtap*GI>I5(!;e;LcK6?D2l>RrpyQy1Lgb;EUOc{m)*X^!!2;+qm{M=_@ObrP?=BDT&NTpH|{&h(9YGW_wQ%Q>@%`^bvaCn~q-fn%S<zT7N<Zemt1J<ZPG!q}QS#HnTi9Q3Jp>;Z@IpzLV(5RD*chkZ46&`pMXrs`T+F?K;xc-55@4|C^gkpZ}@dsJ`^RXiWC76Vfwk2~?ZJjEhgufr3?^C>VnGGD|n?r2NC}5Fgx<eKT#Jy)6Orw`f=sqP~Khwm6%*>m&(wRJ1WM@V+<ddkzu@A7RR<^g<5t1Ubi@JPsce@0=PBnR0~qi4$7z8>YY)-$n_h^K2u0RbchwtIJ?}xK#0MI7A`D!`k^sCwg3blAE=$D59L$X{Bda7g=()rej=g5?4+s$!m=WTJ}zeH%VfD@c^7+WPSo{sn8q1VacH>p#N=U5Gv0pj^-D#+h~M~u{E%~Qg4&bh<#^}L=lIuBG9)2rNW8dQ+q21sB+j3EGT2EGpuoaSW!1jQ4@kYV=56PJO&4xwrHnG!;18BY$CWKEKynEjZj0No{~u?b}k!m-`AH(G<v51nfmnCeKvxw{!BD<#+pu1m|d@Hd8Jn<+l~6}%&aRTkRzc?_N5YXL%}L@BtS)_kE{4bMUHQ>LT_GDRmhHL*=W9dEKBM0rma@dNKV_F|B6VR7$vmQsYSV2jbJ&Hm}!ej+LR4Y$=BBsQhc^K>WKI@V`*KX*>9(9?V}hVrdPw~7L!4?i8arxIsI`0qnV0DD|e1BTCCA>Id!+&!!zR69p`Q;$QK{Q6D(U6rL5}XHSEWvc0ZupP{rx!W5|w8Q$;KlKaEum3o~Avywz=DWkj*;Z!S<`ES$_$-6w;Rt<P4vP5e&w&Dz=y@G19B$UcLf<=guTXMc5#`wz9VOS=tPZ<YlgDrGVc>rNlnPg~MBZl4z#i<cIjl-cYWxb|4t*p~OSV^*Hbh_Bo86VSP1ysv#?PdEJxwziB(n7@9>CrlqBjKZ6KhQ7%%kF$_GgQWE}Y0B8Wp!GNOSBuKST<=mvF1#tJZX*EM<<g{wJfZ^cx*DMx&XBSVL9=8le9j$*(E*`dg$YsAqsbi{Ee`>^IuldBGJc-nr^BnXvt=<bt6sE^dwf!(6&^e?0ZY>Um|Wv`?9D-Mjg%o%%TGo)M5ZR3Omg!K!uACGCuz{KO^Q%^Id#5#C|^Eqrp7MzPR{hw9QtxB`XU_qrXDU%rnaW~>KytuhIXdTjP#14bQY!_wlRuu{tOVp&u_3kl^${p_dmulaG~c%Kw9F}QSO&OdI{k!8E}8-<X$N?loYa@$r}1d1CbJBP&1b{g2wZ%VND=*ca&A{WQ`xts)+QqL!7E>uksb6=@xTK=Xg08ynHDBQn??xu|{`60x&=TKffc}6uw5Rd4`x35EOATCxJ;2f+R^d$lXf3BGj#UGv#68NmE&+Z<=m5DPH&Rs%Ogl(nTlra*F>4*NFcTKLy)K03q_6wfnwc&b97EzLo+~_s%gcKsUjWG;4~<8$RNe{Hsub{gV>u9J<{#f6@FkvOZBpj#0-8zEPZ;rb|OC#rt=le=5`i{)Y3-%Siy}uN4ycc~>zC%ZM)u-MgnRczrzZ$Ufv3`WRSmf$zN|BmqExPKv<=4Gjae1wsNCz}g-V11Jh8$vjpSzzZ|ZwMxW<kOMN$XgYjXp*nC%((YYjG3_-}HgGfiVcUFkK?zHbMvH<G5e)w!s*xFO7(sY$9`$_k0mfC`SD~2ml}qXJNl_eLP6U8|ZGqZPm+HnU!o64^{LCxsNavOH?eHbq5H)HN(g^A*<F`8ny33MaBeeVvhXl7*A;J!4L7FnO$(w~fgaf&w<^+?0@1g1|S#EO@<%#xo;foL96A)47&*=Kret0VbHFI%K>JG1qzvqySk%Bihs(KL({-@gFjD1t`zmw!I<52yF*0QlvkN}J?T4#|J;=AH^J&JQ6TXRB?PMKSDR>4$dsdUOIy@w>rK8?E&MNRdrzeMYt{mf-&d#hkmq)zw&`ZUS}ZMOaij@2dWZRxZ3pGwVVG;S09TjmP?j0R?gZ6*LBV2p@Rm;{VLswo%4l)fMsg-fh;1p|L=?r4x#mljJx)xq*_S*Z3~PR)xb27vc<EC@^hkr)n`#e#hSCN+R>IW>4N$>2x`A@UFh0jT`H24WZi&H-%$y^>7gM3zeMa$@*<$qK(DufIr^lHQVHTW12O4S+F*m`5N<gh8ug03ghTcqJt%SlF8F-|UnAE#*Z7liU^)0|+AxOd}0U)98#q0brV;0l+Snf8!7sL5hQ5I9-WX6-qA!bd^*t76Ifd*<C^#0{>{C;BVjlu<fU8LTCm{0|26#X#u5OO9eIsSOv6KQWmPE4E|He{!+@%tWzBwg6(905SeNzzcr9{<kc&BMluR;hA1vJ1n4X+|2oR>(Fw@L9llW_tt^lDzVjluSr_Ip$xtIxnD~7vJasV+^d;KPQ0>U8mlqZiyV3H06}l|H^kMlA=*VhA`7^-WPgpkJTJXk3wml=-e5xjbAl#lp(j<W5A4E2MGu>wqViPiny)VmQf}LJ6NnJiF9a;-@b6af|pCZh!pW?Z4Ui0w)c=;6QPpt|dYj&9aDh~du)z7<-{}BW~uH)q{2zq#8M!FG1gc{Mn2<Q}Kv1D+%<$@Rqyl4%uV!AfL48Rm#=NDRZON;DZ;mm*K{=6RA=#d{~UF5r3EycSuC!(6iw+KK^hUWZnB=|Cxr{5GT!;$lPcfMl2gDGP61=mz6(5PVjQqwxT&ezEa^;K<iO|4V?tGTZ~F5qkIL$J@Tvi&Ql`5&ErK}})2^bcAfa-D5<7jeo5am^nnv{Zz~FMC)-KMI2Y;6sge-=)#3cSuD)Im)+FSUirQ6ulAvC8!XPDME^OmSyh$(Ibryn=OK6N03*Nj2iC{gL`)@`QSZK^UUJ{L$r@g&Vh>?YN_xH<f|%;33jbz^;h8XKRW*c7uDERSO7wZpf6cPPb=Seyxg7<;Xql_5i;N@NQXkVvmR&&og(Fj1=o7=KE{@9gQ8ickxYvS9E;h6%AD$52Yr>%>y<<J?Aoct(ZD2o$U}5tv6Dp}&1043a4&(kde$O(E*VyrBA)5@r^2~8^+H_#7H~gdg*K`h5r7dU$g3y<TT@TsJ`Ta}SehgJt3kd47$klX1!GiE*ivq|M7X41;|R-RtMK=o`NK{AjGk9~LPc{35cl8G@IMIh66+*zm;{V4RT0Kgi1uVPZooKH8%kghh_3?aHq0u8`QL2(2_DjH>pwH<rHTVH(h%q{Fv$TELJ(uhXki4Zqz8cpPz7lD>i}1wIfokwmsp}PAiomKpj&8&|5ugue+2);4r%GFnji2HoM>sO({HKsGh=&yXanF#2=hva37X{{>%Up|6FO>NaPdd&{soXPFak{I%m9fPAT4M@3nNe?fD|6xH7u~yWfR^Q0H^{RpJ3Ao`bu<TJhLd_zuET-IpluW_e1E5d%<g91rJ#;fF-bs1L6Y+CD2O1UWo}Ob#f8=E9m$iF~2!**AM6bewGmyLP>TsQn|u^FDd)DVUnfTR!#V2HZ74oyx$B!DH7StPN=8oA$WecMy<%kJ0L#)?cvVX=i6Za_U%{k>cFp#o%3>X__3V(KXqYb)0gAW7kT-54P^fT4p#+Rq!0p#hY3p-Y0m-0sC)bk$n?lrn4Xhr8t4E3T7y7=F{veE<6{8T2CwP$$90x0gfjs3ts8}Pu#>~Amc^BfXz1xmRSL>+y2LtPo)9*8*z;zDTO7LGxg&G90^J#MGqM2~Gv%A{&e|Gxu*u7_7}I<uJqb6$p}TT5szO!zv(5a^j)m!@ysmT-Y|m%5a;Hh=5tMRV?5P*83K`+Ry66v{@BdQBsQ%i{pENmM5DN5#a9(GV6-IgG0Dkuirf=Ve!7mVzWpN9;tr=8z>n3?)(gJWP&dyX=0VEkaT}ISJS;PMBU29SqmCgHcfqCgCFAhg-2uBI1e!@g#c9k>75!!{B>xEgoxsM)*7Gv-Ptq-X(*4Lagmu|5QxX;h=!n;=>{IBq1z#C`&H-7y6RsD<{UPWoNUIK{aYnI%)r7abyW53{P?|xOhoOlrcg;3nO9D}of%IPq#!hmLVe^7Awp0l}yH*neN8NkY%xD3}A?VJrTNX!q2T(ycSc>8GLo*)>srY@;GT_~v3yK-1OxYWJ++KMU|fFI;CZz|=7)tHjXI2vs~xs-9rSjLZ(V)UIzA~Bnn=dM|)VnzFmc*^9lu3flRi$NFBwh2=QGc?+WrR|ZA%G(4=0IMhkY*M0I-qs8?)ibThmrYz%yh{_o3VzlvsGL=bi&xss6xhFmtHpigpOK{7wT+jP0{B1p=QqNtbRqT-z}%Z-AvWslQg+?PO{N0%A&_5%yd6iYL74%{5r%~Jfu93f2?ecZ4H9c#&&4U-A)q7=*6&kHrgB+B@`uLd1h#5$aEnU9T*pC&VcSKt!`BK|lq*AMt*J(rgHlqG8a~`3sBHOW@xg3e+_b9D!lo+jTWMf^d$mHe=x4Qk>JPJcNBUu6<GRw)pC-~dyDwl@;bph>h(NCo#V67cMJ9KqMdk_=Dh;wWZ6+a|vfRoc`zg<?%W#ZIJ5-egjy4b9u*>ds_B5gxqTOS`JHO*}S@->3@toxOYCvJuRVHTlk_i4F|KO=#xGt;Gl>$l#(ei91@K~-rUNY$iS)RzjO`Z(`Nf;Y0aY=-~_yxB2XzL(@N~YdLZglw?ME4v-V;b@^X%2zp5IA$4XcN;-b8@5j8*x?F%-lCfEUNTgN^x$+^fAe-7fdI&vp8wn>&hQ=jX*P31!1mDuoIj<0@FGfq}O#m*s#h8%?-L=<;TV4DoVK4c!O^9aE#}+0$|H0dnaB~TxUUP=8CNffyP|P=NLriei$O^LzC-^1f2Qg@?Jw28uRlzT8t8ebFZxmq&5+1)g!}<bOaeIjjuU^eC5NP2pEe|&{(|~A|7Ay-;a}_o+;%BjfVi!c_PpE0?=}e6_Ly#CFkf_U>l^rUtx)hKdvx%!>YvhMK=>#^?1x-<del<;9`uoPVPcF^hDRjtT^*^?D{e95xP4A&SW3pZbZTc0#9B&bTYO!#Fvnhp~-VDZJv1YuJif$ci*WIx8Tm{=S}b8@tog`#pOi%J-xz>D{j6%pMR}kznW$R!5^)D%Y8Z){2@Qt!!u+M+CpMKMe-*I8jvflc07_!=4{Qy2+JmN=Sas6-c6DL%U;u|!Kpq<r-;v81Mc>wD!c|LpBtNr^MZ?1NOV+4G^wM#b94<`K~2fsbI}-&wd?c^4p>FwbD2hoiaSJ)hoA8|Y56`vKD_D((3qv1ME(_U{%EopA|hZIFf>dPn!tJ~#b$u!E&OF+1<f(m+0f#kPqC$=?@t>6JKls>PsLlvV;TgLc&Z_MGX<`Z0pLb@<xzIBpsjyKg`ZqXHck-=;OFpUtRSvce*G~no->7@ch`$92*8Qp*obNb^zKf<O>M+7d=RgMavI0yv!m7l3lAAo{mkgM<ugNYR5Q7zz!Sm`&z?QED_Z)GQJU;{yK$6t6}>eZ)2oa;t}~IraBg?Q0HZ<M80B;Cll)BNZ2;?UUcGV@v#6_-`As<g+60CFOj0@peoj)t@Xd0BUf2Yi76-&xv|x%5R3-&5B0Qgj^}}2mQ=R0zOU9C-C9VNAeQuHiH@9WBaH|_z&q})dzF(sG`LvndpE}9f($W93TYr)`-8ezGm-6xgwnhCRD+9qVoFdL=^Fd}BgR(GL0lSG2wp8@Xcc#iUCU)VbQTg+Y3FTn{9vWY*hnYYcr*}DYGrEi0T*MF)iH3WCkKvBQRMLRtz4}NPJcvm;T;=>xHO<oXdHB1r(L7=0HccT1YpLxCU&}JT-@XEq$}(Uv`rj<{uTA(58D#pw2LT9y2`mRq4IoU51q)!B5(zgYY6L<VWzfQ>r*pMnIwJ!LI7ek(1>{yy8m-)KYWUY;|1%&(eMxcPm)le-cf+YNc}6U=ICqW10R%7=+>DmO2Bf<xT3kP+1KcMDS7Cu4a9Tvy)Q6_SX{sSMFyp@NnBkO58S)o8Zxfcdd!^OrQ!0(=|2C_$vv;yJwE4eA3$!tUNH2{m@b~-lNvn?&irP=lAe1xjaJrEKzkC%z=TeZh&$wwLH6<_=#PXWb@SMj&kB}MCX5{x?$F2Y1<0$Tv6_?OFXCa;nk~7-xU2Va9_?}Iw<b*f6S^99a!!U4O$JO`MA5b`(+68~#8~NX<`a@IP=pn>T1{k1c?U-%i>Jdq!&wh~A4~7Qd;jvJL76{#1Wq6-Y(eF>3ynCpthh!=~BCC2Ms*fLy3-t%g-MYv;{HcW`(D~B;%JBbhE&jvse@q`ho>hP)FlfoCF7yK(8&|CN>;i71w3XIu*qcEQh6BwkJUVtpVFryK8K9YPozy#t)4CnUVPiH8C6a0KXI>5bYteGu!+z7oztiOxC$f!~Mhhl@0l9X@il10_1Q~jaW0049FFabN*PH<+605l~kW~waOCi9PJ)i853tG&qjxngH%zY%S41wsZEbk0|?zex8m2nd<=L{M=EjJwJ#ufo37%3rGxCX0YyykCHKz|J>(5<|H!q!sc4GOeAyMkQR&bQYr|BfA4ZL@t89FPC`6?5^nd;?<tdmiz3#{8l!tZ~bzKWE)pV3DGj#e55X!Jm+BPP0LPkRE5XIq47Re646HJ_B3KSA}YJLwT^7GdoqV<zf_)`hR0&B?tWwntgD<Ic!FQdJ2H6urDHqnrY>_4ih4(d(O?CIHoKJ_r<f!A=+IP1Zw?M^;J0(#|MNG{->Dy3EHSH?H&LjMCVf$7{?R`oI~?7gw?e8eW}eSh9s3{<){RU_v*nLC7b;DRU~X<kbTibqZwyaaXX`Ob?gzn+^94guhN)RcJu+|pVIihxck!H`o|9rB0ys1)_^0w9x6MqphF7$lZ9%(EkyKZfa!TkCkvgP^o*>1hG22`8sf4>MAl#UocEcdG!F^ac(X4b*xo32ijS@N)TWZzM+6Ce*bc7#e&bb(C%I$zMESdW|2rjq4Yp;rm{_)$81|T$Hkl-TS}L>2!~jazV?syl%uut=1QZF3S)}vIWO>^v$A2p{(!UDLOAk)~1N_V$6O`M@p?Yx0FC@&L>O;=SejAT&Cn16WYhR}z&I-Pf&ohXw3N_Z@p4T`O@K7FN?}S%!m-%X8!JYBOl=`1+{)ti2wd+h0TTBul36}jjV7oeCsXC#QI$%XQr2=g6hJz_)ohepbrfDEZ;IFKfj=6X*@Vl`6oxESGrqLnT7q$e_$v+#;zT+YAOo{=@cWhmwiO}>7VuREkxSEhw{4|E$@Il?S>wX{!6{(hWJ4OcEUP;6TiUt+#PbChn?ANUSCXQdNS8-#y5J3oEsw*yRiF@;g2VIgM1h_9n+P-Bgat4P80=!nQ2>*qVUXxE%tgMZ({&oo>WXU)J)P>5XUKD8RMu}JVl)@bN(OEh=MzDU6g{I_&cAU$wvV4;Ld{ve5?VHF`u`h3B_R4NwMJ5?xb^KoyfInBRKS1dvJ%C?82^9!(2jJ5^Js>%LOe}7nD41t%sOx4A80QdEM4&@WLZJ^c{jLZj``Ot1MQ*jxsau{`hD7=8D=4`24s!S_SbDvD{SS_}f`z2s;aH74=MZ3xTAC-l6EQh<R`50ea-f$W@^yv@c~`D(YU)OPqG@dVq>diFjj@hBYZPEu?=_$M$|tt061wmH29{p!T}|Vs5PN>?$eCf?N|K_J6y7`|E-m@u?41=Rfk23~r$pHtsoR5Q0swDArpp+hhF-aikhM9bF=M=i%9V>p3Dp&YA?}a)98Fg+K$=$ezC1%U=<~ZQgBE;>-bq%m&F!cPp0RHyoE~^-!hxRN$1sXv=79wa?d3Og9njxEl}*Ny9-w%@luh0#AAG5Z;(UVra@=73(ErLjt0%%PyT1XdS4&ye_#spQ!WUPoZ3X7-l)PlhLrABn9tO+Q;YVp!pJGdT%ICga*|(585NQg-q|rsUU*`^EAm^gYR+Qn_#l{Eq6y`e7+@rxzHqd+lkX<Q2qqS}f3#ve|!${Yb##MkuX%p>krVu4%x7ay&U#*ZHmmw{G=hfeZsrv7<LhTiR5c;l?FKOncJWfLV_!i-0Q~5!_?lTa(#I{g-IAC_Tz*7S9rLay3bhQFkAO5-k&R}s&cPOBgWQWUexdvdLT5mG>_wmfoEbpM%jl+E=gk__;kvkE)2IUb;UOakl-3!3i>l7~wh<~aA{~fer48LAjHsp_*3H?)ws{OZ|BlJ9F@8$u8I0ERtG*Jqa@YJ!JBr!o23&E2cz29T-@{AI2<!cg>78>(U%bf<a8cu~!ZC&JsRXJ~7sj*hp$NpCs_UCdIceol7fB*)d>#2AM9Jqp5>Iz@5x@B`Et+6V+I|4ii2B)|7M(%k==TB*gtb14gX7q0i`?11&f$hxx{RFbDf|B}Y2v?x5f(XHzJy{T&gxpwBswbP0sWe-x_$I>mo`wm_5-lB5y}<Jml69`Cj^X%!s-c`fM@aQgM*nKGWVWTGccfVNUQk<#b&Cn4MpiJIMVhWhgiaWk4%oSZrK%B7f#DtWD<8Wks#=Qv4Tk->xTTHy&CS(<#L^Vt$R_<D(^rnH&EZAh&WF_SH^4L>^E4dOfh08%;=0bL3NGx<@@W#F3*q-%Vik>qLQl&x8esp_M6><OmI?6JEad;E+k2(Ue>y8trR9%(3=sF%Eb;S}1C~fHeAe2zkisf~u|HP-CaU!-ET^G(12&OCfW(aukApajMpzq!5!%@dF1lqEXhwL<!+TrTKKaW-h(!ApMR$lEv@aGR&(E`(MA!IvT^bJ#96OyYX|*bv$ev!+h&opJB-QNrtV{VlFa6g7yl?M>5q1b<H2h5D393MFXiMK5-$gGkhxXPT@lzjBLoOj1Z|`K}Sf4di)Vww50L|kFBi=@n9Cd<;v2JYJN$<E-aWv8=q;qP4ZXGkcnfKC<J?qy&$TdEpPMG|ti^n^*a4UMD?3SN;(Gz|2X?8gn_39|7WfB)q$?AKlcOsk}sRz2^BJjRS^XQCW%qe$WLLGc`h|2~MhnKU&h*0yQXrJm)eb6;3iIJCvV{ek(ebwH(6uPgr{GL!y{;lVKMnU`{Y!3sB@H1x&%Df|&+@{2RoI)an0S4b7xuRzt{DsKLiKwq4`&|%6{EGc{;k90PK;HUX8S=ZYsWt40!2vMaV)bZk4@6YOpzNDWD<;|2(l}sOrPdt~$8R|V-wbEK4`&TZbk*=8#(AYW=A|C!A)WJTQLtr7-w|zy!WA!Qfy_--3<@t?Ae3y=OEaJGf7{|<35ED<O|v6{|JGwxIM`a&{aCWBcSB2?Wp{@pWn2@*7L)t*RVUSaC`i-$8-M>g_I^Q>;t1*sjcSo+_1~(*5jg4yb`4waYsE+k7jcjH>ijfv1ESFeve47T5>TW8P<;Aek9-Yc+Mj^MGGdKW+CAw4n#MK*j(99FFC@``n0qEy1pXCRAge|r>Vw-1KLco%s(U1LFFjT|%SDs?ligIz%~ks5lo~@G!hwjFA;Z1EIhS{1-UDGjOBqq#`!X(Xp8HnrcRMAD<kRph#<&bX_)ZV&W-vN5teHEU<Z88qmc9Z0j^WFioFy{k7_n_k(mAgR5D!6rdJ*8S&B5RL;x`*f5ljvKv6}b6LbC1KvS7L9@0PLl#hgNoL!gKxN`Lh0vBKw$vB~lB^(d<LgyR{?C)Ykd3`q;zBM`&u5&pP2W{fP3vYM<Z%In1z8088<ACzA&5`1QZA^q)42P|8aWc^m_VieE%(O=hA(ZzGa6NEoTw9esCy6TOIYvCP06%@8{gpEoyl+d|^G^TN}C_`hRmR@rg<auA5t3qLFv5lG?>6@5D?OIW_6!U5gYdf(gqefQ|-8uu9wdy63x#+C4(j7?>nUwXQ^-6bLmP1<RKpdAg51gb@-0xOdgb4N04_fb5^gB9{nGG3MS~mbUa`R6~Ghi{A$OW^g;!^J*VSL>%uXmY}g=+yOVDLy)BK8%_2ftUXal~QhDAD#!ej^lRT=~!z?+XS$|9!8#6)!JkG%6L*xH=bht7&0Rk7Pb7P)miyTIK>&2>87x&Pt4e=ZAswuNMu3>X(w;b9$Yju^M^7TGMmam!Ho`cutg!M^q!Rc=?J;Dq<fy)_aNjbJ>-7+x9|i65TW>-uCgf;pfe6`VAN>wvmuyzj`8|<ewXE`+NKGx3~TK#az;mBM9RQA&(W?lYk2QoZtt6ryb*(vR6xU3Iu2a@g1Gl=kXylp$C@cX8!i})9gKxajW1$kctdD2Kkpx>*B@~?9VcjYWYR-&3MKJYwRB5&dRlb#wnt2jOO2ktn1!oNV!_0Gnf?@#mG4pkhy@hPswW5VAH_Yi8CzgwI+M&n|TpXnQUNoYOGW4#!u?L#oINp;}=yISvrq3(37#7Q;7z#OI-JNI1-~G|EMs}hhp8Q-Md|DKM8!K*<BBGgGZulu%1>|NyjseYQ34$j!=;W6%Dh&DHTO!?P{>llX+XMhIj*1uBfH*mLi2t-am)wh(#|{X;!q`$ccw+Lqy1^#m^g~`~*gKIKU9V7^9D`cOoE%(INTW6R5J9dqH%~81@-cZyJe%{j;1Nd})eiHJeEVS?#w-<;Asf9{olmZyD-+IW)Y-FV<U`Ooql_A3YxAi=<U%rUP=^^A?zR#3QElklJ6dJ!2P#vF3j)*uU6m{1j|20nCqAj!Ie;xM9;K&xqrnf))JDw@Bo-!x|O%KL=54M|dcPUC(m|z_%%|pCR<j78b+w3h}4<Ner{!B}LqXv?6F%!D#y-jz?@Cq!uh`G*Xy;bqhri;8U*TRA|M4;KFa$hhv!HcgYJIE1pR=S20t_Rsg%ZrcUcPfj;H2>y5!WGmK-6SxxOYBb2ALW^#oz)?$<3ga+kndn0w*h|W$uG^a5gb;Q7i%dww^=UV>yQ89n3Z3Q&Izj1~CgYb&xhwHuOyuOCyZtef*Q?*|pI2F_TQuUsTu_S618#75lpQIZ-*OF+UdptZ8KJuY7Y$_g>sjrrmQn;3lr%3j_=SyjDq6j_Hy?)!l`nkockIk`^uZ$>(Jiv6rnTl?w(2Z<Xxvdm<d8zac6Q650$g?sQP5g-%QGWI<70^9C$1-d-whH%63$U0+CmV34q`xr1c#PQTy({f$Q8ep%@BsKYU{yx*XJJ?753FLY(7Wk8v~JPwwe1zEliuQ*(GIR#hJBHO9UX+7epUPT0?S-X{$CGv{ud|w<lMBeU9iCdFU6puf4rM;SWw`Oegg;E5<h>jml3pW9TL&hu1X-V!!Sc@5{^n|5)_vrgH@lc^*uT8E-~Q*%-3w0Fm!X#6q%mLFFm}}OP$p1%0<qkpp9cmV$CVzDo6Hx4NrfnYCy$?+VGF}^^>rZDhMLI+*k8C)+$@ZHs=xA^K&pL_m+zgs9@9}c0!2|?KYU7M4s=u5bmlE!aiSa*#l~H%LZg*D<U>$7j*0D*sLoNf5}Y#P4%am4P$XjYYiepxa|-QtuwR92YL>~{IIH!GhJU30w7jf^9YVG-8@JnC^ZjgTGfWIo3YsHmhzGwg`!VUyEf%@?O`r*^)_`}w+-_qdyAoD@;TjpskB0(&Ms)}3^?*bK0}L6cLnVeov$wH@>>7tKh4VDS}*uNJ=%|FGwiS;k{PixWFF6mPzmv_siUF;SWla=**(}hv@GGB{6?QUE6S!6xvQ!p&Ky;(kcQkPr{fK%hF<-bUHD^jkNE%VZQ=i-$gd7!bOh0#0Rm)_dlrFDa72;trB8NU92sv7F!e<?yI_^isC$wS%BGOe5-4cxL+=&)va*2yYdZvZ%1k&P|D+UzGdq$ghyABE_aq*%aeui_W%+X+=A$6^<6U9PJ(kP<uJcOrGru4L6FE~-f0dFn;HEz|Fp)5nVRB{;8evRyI2z}vx>k6sK(plz5zT&5)RU5}@Geklg)mPjlP8bqLb~Ah%*#?pQ#(aGweqfv_p9Z=hvOnVxX);+ly+jmj09~kG0*2KxIL9?y<dkYKB3gzT&t~)<mbF^o0b<^O1^pZo|O=9oxtlacZe*1jLl>fe$LJBxn(2Z7sG-d#W@Q6-y-DI(~26Dni$%4@D5kSgJ0jH;5tbo?+If6f9;)lT+D0#|0j{szNex+qS9odO?xRV+9gqwR<sw<zHeHzY9VRgNLiwNPYW$7MbV-{v}m#Si*w)i<TB@XU!U*yd(Pn;{NaJeJZJjMXWnyN@9Xt`y{^$Q-<8IC#~#Wr_^_B{pzr(=^<a+KrE80Bld5u*4~MzbN3Bk_xyO@7b97nNr8brFzjHPjxVww}?m%utRq8b@mBORsmxI>OKLslG%3WPF0IAo(01Y=S+4zR9dL05Amxyl8$IHZ{2_5QhIC*&$6wcS*S(M&PQdLxS^ETn;vo79Kql9F8BI&q-rrF+<y^fd=8cYj%hvDBC6{3A}@@Y|8d6(SL7X+ybp4Icr3}-6l6q8z%!yXCPVP73;;^SA(-gSRiMnZ;;Y|?CVqL}1-t7UoXYdUAu8ohpw@cjZ=AJl|S4D}c+rjzb=(sS`q>tz0L&g2TprE+UcL!(7eIMJQtNd95Uvpe%nFI_P!aLC4NG7-pUSn_Rsb;Fk^{*rL9csIj|&9}n}{ayl}X&*~+krqhF4(8iFV4==$lATk`=b|LWtwWdC(#WYO)M{j&W|o+f_M?oNMigJ4AgR6}S0h`Ir*E4?zSAU))?SPLf?svqp&8}gj<Aa*H0GA;W3jC6^U}r?RL2;PlM%!}^67eM^j2AO%Xv$W5y9({cZMo<H+!ZJ-;+puTI-u#tQ=oUp?}1&g|4D|Tc73VIhv<YVz>2Qhjnn1o{E=|uW%MGP+VI2C{T2NuEU*s&Sy*f#9~iHY}{pq9G8>(D<%l|*E_vA=NU6I8gD07IrMM>xbKCg$Td$uYI88aK!@(3n}jPj{`4`K3!Mk=y){`@E!`I4bnn%E0b&x8-nN4L$^GLKNz$G-r4^UbuGH-dc~;4#o;S>1qqDuZ@<Gx8a+P9AkD-BF(dg{ZhxWmp<xb~S=K0nz7YNHp@@}RM4-8~yV6>d}%QFeV%*kXp3Tkg^kZ9^hjnc{L*+^UJc#IV=WeWtmxYCguiy6pN1t}=Vh@_|#YN4ASZPdz*GS3Yql%c26k&I^<zib-vOst-0N3`F#EV0tOkS_LgmLJa<|GB`8&d#ATL{10uGMt)p;>ZbEcnx!dw(V)3pMTS;Z9=aXz^wRECU5OF$||zCMULUJ62_42?~_<b=}r|BtoiVUKh0=@m+k#xtPXL4*VXvr!Jl%=SxciXFlUvxTxUNh-a@%;Ida%Mn?uQ#=*f;~JIu4JxxCJhJx0nR%6(N^oEm-988>>qx4*(so0tCZx%-f{*feJ5ndycrPxfp}75i*<=bi(o%$YUYm1GJj!oYmfJQawzMy()AEa#Nhxi%whWiRa~ogkVs6Ueny`DvX*N?H($mBT?2+8q~b)QpW>x9>_a=%ua8yUO}ZiBoB&x~9>33VWrWw(+TlgG+qloL^}7=QkdEvW7fsPErl^sh<#<0X}gC`^Do0k$zp^jsdG9$%y%?buDC+6A5hNh!oD7$Rz6AbqXXf-!)R);B8b9%TAcbtQyJ)Tp-fwU^aK8)%-W1P1M(F{^dw~mf+L*4lj~yvWvWus3vo4UQUbd-B``pDPc9Glf~kOJg84vV`m1vUrm=3<+$rk^>sydam#kRQPC{1h^mb~5Rtzm;rm&%JmUs&T6V|){k4n4P6@@kq{G&Zu1U#Jef3IImGzc1t0iZ`M@t78Z+hU;5$`ifQ%CwH|E9Fj(Apq_CVoGSiCEHFA}L>{KGNSv#K~+y5NLjH+&|z1M`+W?LvuD3kpg$0;&*2IbO?^U9?5liy^tI3WE(w;xnAvIJ;9?LmO>K(yr^}Rw0k{~URc$CUsxFqV)<z`oe|kZG<KO<DwW}AEkTB4jy>tE3xOJ_){jRQRO9H^d)@wU4Rh?aV??S}<<@N~TpVl_^-+~0&VmE6ohcHfcT_FNxQ+bseQM=c`tzc5m_r)7_$V)(^Y%1}G^TOP5(-;0=W65VQhHvT%qgywR65328&GZBYzSl*gjCyLzG(uN2t5`4O?{2xGCNsJ5KKOtMbJQ=HZpFld624)s@^*o)lX&4zINA!W>D_Eb$)_$FQnK8^Gz>Ur1h(ufUv_Wo8(w##3<n+TUue-yE|J5o`z2<e{MjT@~en;V@!M7RC@MvSurLrdi4vNGCoTfN|Yg2rlgy8Amb?#*z><T*2Mg5$C{WQ<X98)108E({@%x$n4j=i6Z2CYYhwOSk2Ntr#<3>mPd(Pe{20fYm_PSe6Z3~1Ya*44qJJK_DEfzxi=uxZxhVSYBo{^hjB-)*4<Z*u|6y`b^p7AHMgOUCQS=WX7e)Wca#8djAs0pLjDY?joe|J~kuw7N2Xsb2|Afv6=%39Q0sR*{BcT5TX9V<L<&1#-Gn^67f1NV|`p<DjK>u;h2*|~m=wIT@zet>k{>O_m(Z9r*-;av?5@-Gc#F^+{;>@2<oQeLYi!;&x_u@?SFLCC7*400QI1~Mk7H6V=6mcf{4-{wq58Tzz{}6XI^w00EhW_QQ_Ft~gFLyQAEA`7=?I(0sL;oGz)zCkZyBhlEcUMFIfbMGOpWj^#{nxmwq5pVyHCx*9w`jOVGjKpDa!$*!{)=ePh578Ls940&x=)dsAvbqQNbql8S@n}7H;22QGxjKcu~fBOW9V^TTHQ#wm$C~>7@t?jCGX*uVMiX+68Nx4=5eqeW-PPnV{g=`6|K#3`&~c#v2Cap!M7bT2FzBs>NO-82xsH^q7J8z=6NzGbyG3ql?}b;a@?Qh7#5e**wbdhBH=(YBvO*_!BgnrK~awGH^JeQxoOlK?VX2vJ@kVpZ}o1WytdR?i3yK(c;d=aMEQAx<EA#A45l-+TNPT}iSF>B=QNd~7ei;r9^X34#8>xNeP6yoa7N4?Mcc`}7d~MX8Z^qD*d3s2$JpB`=8+}bq*dB$IgsTmSsrG4=Q?k)+Nj#|jRm`(zl(We?JOuOXs9rVHmA!fTe>oQfr+uQzM$Lw2C!+F8P{cnY+HPL2Fs)Qh`j!5gTI4YeWylO?Pso(b`>o}fhu;XF<<hBaz~27$y~SFTi+y173$h7>c!GFoLw1FdTx^}Hb`2ilF`A8-nn!g5t|r`k|F02Zk@nl;;tHXn(g~3##BXh<<-}m+o!_Vtv3Fdk>++3t><=erDwb;)MQCL6WaQfNzY^)50LL0yB}TB8#!?KWWt!0Ifs7Av4#bg_$xX>TdU@VkBKy6w}~5)Y#eYF94tA|lQz)eIDDtA5!fshCK8A?!?l?~<x#Y1@s~<6QNiq$!{0>t+KXhma^z`-4tEmj)6n$8D^He}+P6@=u0(C8xMyJeUivo0`i07l6IU}HmCwERz0;i=O{XqFVJOBn5aQNO(VK73Hb%e6>gLwdj@)X&hjy;dlNcDT$?E63T^d=x&~3dXjJopVl~Zaq!ttllub$1#@U>>)#?&8gG*Bqg^gdx)&_MOtN;81zxb@U!CArP~8+EQ}D9S%huZgpNVvrKpI4@VYnf<2w!#TToZZ)!Qe}6aCkEq2@Kp#u+(&IOAaII$GAlgOuP<+735;wIcHpshGE9Zl8tx?=s+r-)Y?E4t<(8sAQk=3OauU5|pb(u~^k1kKgP|bx|K2N{FQs$gqlRopHtM%}d(s`$$dp)(KADro$Wlx{ovn4IB+KE%_(tV0i1q~kEL}n?XnA;j_-;%q|rMgu-#nR1d6&t?lAaAThNrWEm7Z9S@Wk&3wlw&xqV&OX+_9`ZS&%W?(ak9jeV`w&my~AQJxxKIMym9uPEQ3wk`BdfCdS@24O%yc{?Wax8p$y$UcJM~pZ~*m|=+mTESjP{RKaCmHq^Nrp%OE+St(fD^*XJI)gF*yb;~m(k!6wgFB^v3PT_=zAOO3y?<@&+lX{R0f0(3O}>~c9vv^5g+PCGVwvADiXI)7G*BREYXNPn1G!lQi0L4~fC`H{*V?WbCYGB4eGqjvh8s!>>wSM;XMXQ?{!L!xCSxAr<QxX}qsQ<yNIIfhho!;PjQoBJIDuE$>Hx#*i_IxCd;k?aM<2PT%>R_`=Z9@!VAjQdrD(GS9Jb;q#0U%M*<Wn1e7ytyg57t+k(I?Lc(RZOePIu0`VrK`+ssg6u!pAw?V?M1?hMu;C3^U&5VP0flu(Q$YG>^+kbmcq;Zu)-j6$$IO{*^{Y`H^N-kS&L~lO;pU&PIs5^85HYSo}=G=@C{wp-Yjxsd-{c#=a$dp)rOX|ch<;e^!OE94YkVWZyMw8s`JMzwlyEETj)4O;#}HA!$*e}PS_IF+g!X)nnzf1fcS{T?PisX)bp3lGh0fsx62+8Av)+LbU+L<U6}sn3a7^)w#)3WV0t5K&TPbqT<vV_rp^45`t_A`{5n(3qJ{c;GY&SbYe<C6>CCT5r)w-uaI`XHl~SiL)NFpHs8n}2IK=0+w!gFUySN)cM@hs6)V8t7r|P|B*E=%SvGCx!GR@8!+cK@ak7$HjvX8#!E871lR@CH4{8Qm^aTVjn57Hh-o?Fo7W^D~qoXd=}I)r8xvz{QV+>vXz-AL<6o<RR#nia*|cA@=xc{ksKlKyDBaW@CJ#vcYSqmrdi;2>^T+!G$WPn5!a;qzXm6!Oy?>Mvv7mMRf-z9lLay)amMfngGBbQx8%gX`KFip}SRSt>(Jcyy>6m`96Z?4;yLdWt?b?|W;qDgKhL*y|mK@6UMkU7NM-+1c6Bvn#?rVB>wU-Mkr2bc3LhWm~mP4KoVacloyoLe{9GESE!>Ozih|ZspuuLqiEXgCuc4Ryo2it$+1}Yv{jB7)&QAJ#d&h8<SDAOdRK0@wT5mB=R_WRr7kubF>SWocYF-);e-5lvB|<yuG_Ngwr6HWmZw$o?YYRX}_!84_fL3PQN^PAko2PNy$b?d~u3(Bag;|nTE!}E1inxI((8?`nmL_yW5Jxs?467&DPu2I8!|Hs7QEuHGwACEG7Q5I!A7_RE6)u*qf5guI*H8VaxA=?pA!BJE+d1JaOMbWBa<SordYpizmZk+cp~x8yBwG0bb;RF@=lA5#AhM*W@A*o#b^wRC3FS<LnVHBf7a4KXa|+*PClf9IeSsCvx`fTNY_HCEWjDJ<SUl^#|l<j&#US^E5wV$P^c?zD;e%7WIy(oRe9tU}x2%qUuT;E{#!&u?-_?$sVZo&s{GGPjnOL$#oUyADk`!_7(U0z1WU)rJ?%om4?3%*~&_TgjKWAXV;LIe~F*2p2~~2ok`7%+``qQdY1+Wb7P*$um(Rr6my1b@gvdhF)K3{2Tso%QU{-afp(psF!p^PPjMO7cl*<dkVQNb;JAIpyrgA|p)_TW;nLb}DIS5ddz8&j3v$<OkM()p=lUvTK>N<KG|90cvJj@6M`WP|a@1pzQmOet-AvYsB3P#Z7ImiQT!)vF2fAlVNLh3^KaJVCiR*X1?7gC)GfOHW-dPVUwcbzkjZ4Gzhrbn&Yzn*mMQL4kMvY5sS@fFxYiT*NCuwVHL^}heK3+;-^^clS6f`Ox7FIGBPt+0TJ@~TnJ$h8x`DviI!~IrZy|do^lD#}!a~RN<gm-??Y<<xKa|fLo^{)A}S2MDU?Z`j}&8BP0WeIn*4^@rFP}$m-6Y`_9s42a#Okq3UC#|znsu#ghOyrLfvixt?{Fq;B{=a6;kNKys`7yuN{CEwrf35ldhHHMzuQmVAv*ySAq-%c6AHL?t{95y4e!4Y3=AXXi$NUg$e#{@V=Kmi!bz%OdPF<Lv-l+@o%c<+XU!q@5UB8o#`^%~8Cvxh-{4`Eon7_uU3-dQ{>caepPF<M4g;N*iFLCO^{DDqghBh%F`cR{+fK``GxYn0-ocyvI^Ud5T@s`F<kwW5(=^-T6o3Hb|$RRl+w`sscqM%yhaV}Ox&bs@;-9moiI6sr(-t(;tl8Lv5WFp4fM2^f1NfR8);(1rKcU#TGRbU%kt8_9+6lzNJTU#!Xvo$2BFG}o0-VymF>f&YM9vN8$M@w$9b8;lyNhX&@qZc_27rS-3nw{pqT4ZdVWZSX#I=D|uc~T>|4{E#|G~+tkN&aQLeEGt7T1KzS^_Ay0)TF6>_IeYlmi?8gNSv9Q6jxdLVxY{6nH<$r!SNw)#q=TG21T@Jo5Q?R8|&NK3s`2Y4~f7SXWe=?F*m5$a=?)*T=UVFdG`;ek{+HZeCc{|N?NYa_l6al`!hLZ6gwjilQ=0U*@n@z+yp)%l|JDFiUcY<+lzemklhm><P@e#UE7B?Z+U-3uW6RM(!JQK>&)G}rnfBxW0q|XwV99b8*W8Y6R~{^E8WS^LM7kZNB^edBbmzqPt9yG;F1ca^U&EtO`3yt^$}VWUtLW0s5=Orx$t~y<!+-kC_Z<d{rc6Yv1*yxycqHjL+`1(vSWk9K~p_zZzmtxa!0Npc+DyLRDa&}6ZFQ~)?;Fvmlf-4*!JFKW9QtS-hJ4!q#!|UL-+g#o>P>E*(U6hnBq2fw&~5E1vKG%(G8vZ|9|!&zn4`T(Mf_re-+MUvbnIWY`a8hkBbrWbXr<f7m*cR(5=?cP9x#HI2$>yNFRUt#sWii&jWE=n|GQgvJP+*kj{pgG4$N{Od;ZYAt84eFu>?bE*;}U_R0OWRTC0Oc8;leTc<NNuECE?bAkD(riu3<iL;>1LIn4=Dh#quq5i*~=j)U<D(yOkN*EQ&WWO<6w!z1&m>@ySKyo851vdxrW$I?sHt$JaCR2jmHDjQ;3b!L~JUi5=_P1tRJHO1KkL^?a>MemP@gX}(+(*S7O~!Ct2*q&;98Zezmp{G>+0Uo?uV-0#im&77Ytj5<rTk>K+qz{k2+m_oP~*(rrFV(g<LqUF1#`|6(baDyE!ua9nVkf9?i#sa8H7Kf?7yz<m!IwHb90aiS(~6ZySrqxSH6FCX_9L)0MGL9+CGzgP_yXY8fxjaeX$WER_H9te`liVu;)nDGL5N^6LEGn7FC^_KiMW!=(y&@Daumi^LdxKK2*>9-#JY7DF$nhBF~i;Pq{stm2`pO+1-*>V7rlU#`1&CN(mTPDP%M&|LTl&IxcKs?BtAfc5xCs=45AE7+rI$R)#8YTB;$cgett()Nb9ZZvEw3+O;Ql^7<tYI-k-eA1OQ4x3*A!GBaD~Nn66Z-Tm^E?2i17XD_lFlHLk1+q@vra)Z?MUAf^6HHNLXd^Wj1dzm*}JNaOQNZ?q=#66GY`b>MK8GA>itns{YRLt<`I#orzfW)Tmnzw5sZFWRw6)0o#{2PbcL-WVq-n2fL8PQ@$!kfO#Gp$$LSlT#vKQ3KKRX8r^fw`GzlG^&JvDqh%Oe&j|Vlw({BI)Alvz-F0><UG*_gGX<GNsUMILvk(>pGZ5WZWHOQ>Adrvd2m=N=2@e>@JydQ2I@6Yhhh>?(PG(vPu|;Qu^)r79F08be)!zZ!q=o%#ZZfJdo&>60mSjMkzu?HE^cxn6#hxmT(IGc;ETRQwJ=9c3lZ=JQqn;dpUSFgY<E)i6qzC?mjdD`4vG)TvscWBA$Hv78G}D59h7?Z4R~SEwEhu7TC03qwp1?B6@luo4t+V`t`l{+wb=HueXZ0S+8^{BS3MqOf{}^EPi>}@zmAJ{P}TR>Ea3WRr=W}-TPj~J35s)4|WC!FlVQFc0SiIlC!Y7ds%)cnmW*xw1`qXQ}clwwmt2Dz}{%TfFqav_Z*5kD`Ly!AJt?nZNpV4)i$8%_zvxNm47U~WWe7#ZBplaNiLfr+vQ!htTCIdPx9M|crO^!mpS&Mb_{{XqG>l7$5(Ey!IkYj749cHighw~5<Kd3@<xn$*dw8pTPxsm42RWx;ZcrT0h$lxBjpxCA3QkuxViu2vPYBgqj0V*&dI(_+7=m-o(mD7QJlJIAtauSj?0B_j9Ue32&YU)b0r#MpW43|pyg=|Bzh8<@Pg{1`>eLEgT`WFasU0h9tEi$1#-zFFKgMJl$qyM7|?}YagV4JeK3F3;a=B$am@bK`T0FPd;;5DwoaBj8hhl*>XgCboIO8VM|iBN#8XxNqvHD)lU2&nDX2BRYaf_==+j+ykKbN(Skyipm3Y)Uht57ARy#$jB9%m`Y`3AoD^2^?Ool4SQeJ1=%Uj~u?d-{E47=!Lok$I>>@gGyw;c@mFh-Y!G}v_x1TRKvC-ZD*;G3t<RI1u$p5nw4CBbn+#v%F9%kq2ed@k<#d6{zRl1fea{72R#*IlFN2~9sbE6sH0(!~#nX`k~i?A-BkoMp(P-AMC(MVsam^UMW_=eJHivmM|Vuk55r;l*aCGH*yaPNChkEjo9r|Eo-r?QO|TgQnr13$IyKU1H9zo2nz&yW6{739U}fY0rE>%(C*ZeH2C5fWVHHq=R%Na?A~zT=FcgzalyjdwoNhZl=9<L+s8Zu}p{RejYxz38jt)^h?6q-0tfuPv7EmD~pf)a6Yy|`*=>(t;yYhNV_}Rk#*&s;37n!sB!m%J=WUM-0aIuQ5dDZzfOoOa9a5zZGPycEe@|AN1c4e6es8#>Y4kB>7(1@+Uw}X0EfFxA6g=f-JV45P&c;4ifJz#5jpLfXBRY>QdLQkT--XrdDV0<H$Ko}ccx!t)y8akmjk(aRpS_PF}qWQ{JdG7=ewes?(^n1S`J9{?Z5AIreK0(pg76a?saE&c!os9+#|{HUD@l2Lf4K(RmY%0q%KRHz!ucVcn91X;abDkDG@|)y`H)9Y`5IReuo-)BW5}pE~O*(fx#&wk`nX8bF_U6M-S~<rhhF{#+#f$o-H9Z$iht6wkAh%f|W{1QLMFIR!jc`Rd3Ec*WsL+0wZp|nyz!)*pM9V{FrNpl$H3e%9k<qYCchEvN^o*d1+1+&lia|!5TV3+{HZ3W1@VM2!$eIM4`x0xL;p(gD8~4DRbMMBF2{HHYWv7f)CBVF%YJ=@=z~&6l&u)4;?1@&qJ}!&gQnx)^@hWHdtpHmlNM(O4Z}e8?Hm4+E?C7x^FNx<p06A*jigyo0}Os+u46lu&-{<y!fRXu~H<Mz9GD$`47R-+`$EF>uhZH+n?W4UMHGH7p&Y;@f%Pm=5HwN^!Q$f@$YbQc94{PT6rbhtRUyw%2jeUH3m?>VVu6>fSWlSXPg7#TmRo$d=Lw6!*EzXPB<(+D!9GEQ3<%<sC)5Y!A%kl8x4n5z<UkAoeK`D%MFFq$NOr*odpg{$^(TxfR74p4RF*;a8!A`*8toI;IJgTaMu7I6<p-6y1U@0n)s;Tq8>+m4o6kRM+KMbII8&;D5@+zD!4qyQCs1tcyBGxD-cILv=zdR3iCU~05to<VP_$+_^6<jAC79x2S>$w4L~<O9QG3&7Jo4S4f9sj>upe2{KWvYwZmaew?kp^76Z_%4o4k<qv9_Hpg$cBtHcj?4e(Jx^En)~3XY1m7=UhbI4ZXQ6cukV0FC5u)KoYs-eLgy#^I<$f>2bvw-)H$u<Bb;5Ndev_sRiimw*GG*#Qg2`^g173~<~%La<!CR{|XV$AJ%{A;I{I0yry=0|yC1g7KFHaGDzjmcl@S@fHSfz#7LT6oKU8FAd<ZG!7gE3&vX<zzJp?S7#R_7jJn0r;u^n30N-P0s)Q&<G6XdA-Q-<1UUPP<8p{Xa`E11pxHf+drS1c8y^2&g#dl&SADCAK~eERL7RCTbP^7V_X2>1@i?lpI1CkkVE~=maa36e80zor8~|%|9CZ<jink<yKIu59rz8v%e?0&_(s9&>P*l9d0Q5XxRmb<hK=D=r(As>}N*oG`w+w(z<v6I86buw^4FK)PanKqlDBgPtjBQ%Arj!2fDICAoJ^-_oaMUF@D&FNM5R`<2ddWaR@m>Hh@@Um|To#6kzW{(qLpbUSC@TH}0A>N<s2Am6s0Z+Gn7)nd!9msJVW9X602tkaqb5O7@fH9uh-cNepaKjOZvg=Fc5u*0C@9_n0H){QpbUyIP`m{I%*eq(1E8RI?<vqI8V99Rf=dU+UjjfIWE?kSFC-Tq7W5XzVZ)Rmv3M^7=+leiCaA!1@fQNn5q8ykrV5!^j`#I~rlmNpxH^J-c@PU)f#R?d8c0&xK`!VAisMFTAc$@Uv7o~y4jZ!{K^QuS1>G=LZND@T1eb$Y&}I^cmDECz2o7RF(?}e)K?^~?H;4rV|EsoM+K7U>zv~|WihCS*yAG11Y>*4;;BnknI*9VCK`^Ku$APKz5T!nU*ZKl9*f=nkKBDYo5De;sS1rE}Aj$UyxuB{S$MrQpl*S8!LEY}E!#M*adAlGN)Y9U(6$g=I;DTIG4vXVz8zPCZ1-YO=6~|>dgd|uN<bo2^RrU7}lIU3Y?ZYM`_zYP1?ZZ7I=%7~k?SuYd_|#SS?Ze1n`21A(?L*BG_}EhT?SqRkbg(G=_JPX;KK~Pb``};#odXKLeRyjEo$3j{eXzhnhj+qnA6{Xhqd4KW4@RcYft&CR#Bo#j>`eFu;<=;HF_-WSL`F0C)JpgUV!9c8{v><@(cT<B2ok=5$YTMW)Ck`|EVO`+U4(BSuD67aT!e2Rp0$LIP=s$FzPE%<N`!A9dRsvUAHp{fXRM&p4dFEhF4hRr3gI;eq{ran2H`aae#a1m3Bqd*7>^^!1BBNcv>rzg*$1yVa6bVbtOu_-_;><ATpqmUz{CbVArD@2&~F1De+REQkg|o(yMxyp+_r^}vV+$gu-m~W*TFXv3+#|&(7`toc^wcWtid-Ew>lz;ErV|+Vw{jffWbEtIbD#1O~E%4`%WUrLxOK6K0JjaWeC2RxZM>&)DV0#QRp;+@E-VP;-k|Df_C7WiT!5~B-p?=6HVO^<k7&3k!IWw1<SyTksi7uNpgV~BPDwvidTUbBb9j~$|ZppBR%s%6ypIeMoRHP5;OrXM#B0c%6@<sBfa)TlH&j`M!M#QBwPVrjHKv~Bp?A^j6@uOB((rujN}!7B$fc=g0`YKE`1=9U;&T|x@N9weg+}%%?Gid7v-vh<6tCi^xw@L0G^JkM5ZA~T;0E$z5wh5SFQWQkQj=8*8u~Z?{Hkca0K4hAQm*HTQxWoj>MY!yTut`M~CCeM<6hy2C<;U+bSVVBm$FX5DWUSt?F4uB5+~`v7o!zs`Hj81pdY#7PKo{RT<79Ff4{I3?$J=+=t-{gKrE1b6xnt;1`R;vKGED#Ka-7euXa#_6bN_N8t;@rbGk=nec_7ClQH%C46DnorJ)(6235qCnIozgf9$J$q4Kk;S0m76a*%S@P)zY0s>b<c#XoR3y3TV;WY|97m;`b!fO-~QV}`#!D|%mTteh`2d`0RPebGy2d`1^O-JHv2Cq@z&p_lu2Cq>_&p_fd2Cq@D%tYe;1+P)~n2E%|3tpp8n}x(u3tpojnvKLX3w}hpDI0<N75s>_Sq{8!75s?wNDcx&D)<p;r(6WCQt%_vB6$d`p5RBMr}E&fnBYgGeew}_DZ!6OzsQGoPJ$niHY<R4MS>rZZYh9wL4qHVRw{(|H-aCLE+~ZeGXklg578<O<`sOdMBw8=6P;Dls#oz@>U_850IX_ok54T6-nizwjt*dIvg)k87>~t?rs_JPFaO=L^1Eqe`SrHs%isPV4TQmd"""

def replace_once(source, old, new):
    n=source.count(old)
    if n!=1: raise AssertionError(f'Instrumentation anchor expected 1 got {n}: {old[:90]!r}')
    return source.replace(old,new,1)

def instrument(tb):
    tb=replace_once(tb,
      'reg clk=0; always #5 clk=~clk;',
      'reg clk=0; always #5 clk=~clk;\n'
      'integer cycle_counter=0;\n'
      'always @(posedge clk) cycle_counter=cycle_counter+1;\n'
      'integer load_begin, load_end, read_begin, read_end;')
    tb=replace_once(tb,
      '    input integer macs;\n    begin',
      '    input integer macs;\n    integer job_begin;\n    begin\n        job_begin=cycle_counter;')
    tb=replace_once(tb,
      '        $display("PASS JOB op=%0d lanes=%0d cycles=%0d macs=%0d",op,PE_COUNT,active_cycles,mac_count);',
      '        $display("PASS JOB op=%0d lanes=%0d cycles=%0d macs=%0d",op,PE_COUNT,active_cycles,mac_count);\n'
      '        $display("TIMING_JOB op=%0d elapsed_cycles=%0d active_cycles=%0d",op,cycle_counter-job_begin,active_cycles);')
    tb=replace_once(tb,
      '    repeat(4) @(negedge clk);rst_n=1;',
      '    repeat(4) @(negedge clk);rst_n=1; load_begin=cycle_counter;')
    original="""    for(i=0;i<N*D;i=i+1) begin
        @(negedge clk);q_we=1;k_we=1;v_we=1;
        q_addr=i;k_addr=i;v_addr=i;
        q_data=q_ref[i];k_data=k_ref[i];v_data=v_ref[i];
    end
    @(negedge clk);q_we=0;k_we=0;v_we=0;"""
    serial="""    // Single 8-bit source bus model: serialize Q, then K, then V writes.
    for(i=0;i<N*D;i=i+1) begin
        @(negedge clk);q_we=1;q_addr=i;q_data=q_ref[i];
    end
    @(negedge clk);q_we=0;
    for(i=0;i<N*D;i=i+1) begin
        @(negedge clk);k_we=1;k_addr=i;k_data=k_ref[i];
    end
    @(negedge clk);k_we=0;
    for(i=0;i<N*D;i=i+1) begin
        @(negedge clk);v_we=1;v_addr=i;v_data=v_ref[i];
    end
    @(negedge clk);v_we=0;"""
    tb=replace_once(tb,original,serial)
    tb=replace_once(tb,'    k_length=K;weight_is_int4=MODE4;seq_len=N;head_dim=D;',
      '    load_end=cycle_counter;\n'
      '    $display("TIMING_LOAD load_cycles=%0d payload_cycles=%0d",load_end-load_begin,N_INPUTS*K+nw+3*N*D+N*N);\n'
      '    k_length=K;weight_is_int4=MODE4;seq_len=N;head_dim=D;')
    # Verify each actual testbench result, but model a single output read every cycle.
    for label,ln,after in [
      ('GEMV','N_INPUTS*N_OUT','    expected_cycles=N*(N/PE_COUNT)*(D+1);'),
      ('QKT','N*N','    expected_cycles=N*(D/PE_COUNT)*(N+1);'),
      ('PV','N*D','    // Invalid job must be rejected, without starting either compute core.')
    ]:
      preceding='    for(i=0;i<'+ln+';i=i+1) begin\n        result_addr=i;#1;'
      tb=replace_once(tb,preceding,
        '    read_begin=cycle_counter;\n'
        '    for(i=0;i<'+ln+';i=i+1) begin\n'
        '        @(negedge clk); result_addr=i;#1;')
      tb=replace_once(tb,after,
        '    read_end=cycle_counter;\n'
        '    $display("TIMING_READ op='+str(['GEMV','QKT','PV'].index(label))+' read_cycles=%0d outputs=%0d",read_end-read_begin,'+ln+');\n'+after)
    return tb

def run(cmd,cwd=WORK,timeout=240):
    p=subprocess.run(cmd,cwd=str(cwd),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    if p.returncode:raise RuntimeError('Tool failed: '+' '.join(str(x) for x in cmd)+'\n'+p.stdout[-6500:])
    return p.stdout

def require_iverilog():
    if shutil.which('iverilog') and shutil.which('vvp'):return
    if not shutil.which('apt-get'):raise RuntimeError('Icarus Verilog not installed; use Google Colab CPU runtime')
    print('Installing Icarus Verilog... ',flush=True)
    run(['apt-get','update','-qq'],cwd=BASE,timeout=240)
    run(['apt-get','install','-y','-qq','iverilog'],cwd=BASE,timeout=240)
    if not (shutil.which('iverilog') and shutil.which('vvp')):raise RuntimeError('Icarus Verilog install failed')

def write_csv(fname,rows):
    if not rows:return
    with (OUT/fname).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def parse_case(label,log,baseline):
    match=RX.fullmatch(label)
    if not match:raise AssertionError('Invalid case id '+label)
    values={k:int(v) if k not in ('stress',) else v for k,v in match.groupdict().items()}
    if 'PASS QUANT INTEGRATION' not in log:raise AssertionError('Missing RTL PASS for '+label)
    loads=re.findall(r'TIMING_LOAD load_cycles=(\d+) payload_cycles=(\d+)',log)
    jobs=re.findall(r'TIMING_JOB op=(\d+) elapsed_cycles=(\d+) active_cycles=(\d+)',log)
    reads=re.findall(r'TIMING_READ op=(\d+) read_cycles=(\d+) outputs=(\d+)',log)
    if len(loads)!=1 or len(jobs)!=3 or len(reads)!=3:raise AssertionError('Missing timing markers: '+label)
    load,payload=map(int,loads[0]); n,d,k=values['N'],values['D'],values['K']
    nw=8*k//(2 if values['W']==4 else 1)
    expected_payload=2*k+nw+3*n*d+n*n
    if payload!=expected_payload:raise AssertionError('Serialized payload count mismatch')
    if load < payload:raise AssertionError('Load transfer cycles lower than modeled writes')
    job_times=[];read_times=[];active_times=[]
    for op,(gop,elapsed,active) in enumerate(jobs):
        if int(gop)!=op:raise AssertionError('Job ordering mismatch')
        elapsed=int(elapsed); active=int(active)
        if elapsed<active:raise AssertionError('Invalid computation time')
        job_times.append(elapsed);active_times.append(active)
    expected_read_counts=[2*8,n*n,n*d]
    for op,(rop,rtime,outputs) in enumerate(reads):
        if int(rop)!=op or int(outputs)!=expected_read_counts[op]:raise AssertionError('Output count mismatch')
        rtime=int(rtime)
        if rtime!=expected_read_counts[op]:raise AssertionError('Output read cycles not one per word')
        read_times.append(rtime)
    observed_total=load+sum(job_times)+sum(read_times)
    prior_total=int(baseline['input_plus_compute_cycles'])
    prior_load=int(baseline['input_loading_cycles'])
    if load<=prior_load:raise AssertionError('Serial QKV must cost more than parallel baseline')
    # Keep an exact check on *active* computation (the hardware invariant).
    # The wall-clock job elapsed time includes testbench command/handshake phase.
    # Serializing writes and inserting readback loops may shift that phase by
    # one cycle, as observed in the first Task 2H Colab result (2521 vs 2520).
    # Do NOT demand identical elapsed cycles: record and charge the observed
    # difference instead. Guard against implausible interface overhead.
    if sum(active_times)!=int(baseline['active_compute_cycles']):
        raise AssertionError('Active compute cycles changed unexpectedly')
    per_job_overhead=[elapsed-active for elapsed,active in zip(job_times,active_times)]
    if any(overhead<0 or overhead>6 for overhead in per_job_overhead):
        raise AssertionError('Unexpected per-job command/handshake overhead')
    prior_elapsed=int(baseline['command_compute_cycles'])
    handshake_delta=sum(job_times)-prior_elapsed
    if abs(handshake_delta)>6:
        raise AssertionError('Excessive change in command/handshake cycles')
    return {
      'case':label,'lanes':values['lanes'],'weight_bits':values['W'],'K':k,'N':n,'D':d,'stress':values['stress'],
      'previous_load_cycles':prior_load,'serial_load_cycles':load,
      'compute_and_handshake_cycles':sum(job_times),'active_compute_cycles':sum(active_times),
      'handshake_delta_vs_task2g':handshake_delta,'readback_cycles':sum(read_times),
      'prior_task2g_cycles':prior_total,'serial_input_output_cycles':observed_total,
      'additional_io_cycles':observed_total-prior_total,
      'macs':int(baseline['macs']),'status':'PASS'}

def main():
    if WORK.exists():shutil.rmtree(WORK)
    if OUT.exists():shutil.rmtree(OUT)
    WORK.mkdir(parents=True);OUT.mkdir(parents=True)
    status={'task':'2H','status':'INCOMPLETE','method':'unmodified RTL + serialized QKV testbench + one-cycle/result readback'}
    try:
        compressed=base64.b85decode(DATA_COMPRESSED_B85.encode())
        payload=zlib.decompress(compressed)
        if hashlib.sha256(payload).hexdigest()!=EXPECTED_BLOB_SHA:raise AssertionError('Embedded input checksum mismatch')
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            status2f=json.loads(z.read('task2f_status.json'))
            status2g=json.loads(z.read('task2g_status.json'))
            if status2f['status']!='PASS' or status2g['status']!='PASS':raise AssertionError('Prior archives not PASS')
            rows=list(csv.DictReader(io.StringIO(z.read('task2g_cases.csv').decode())))
            if len(rows)!=16 or any(r['status']!='PASS' for r in rows):raise AssertionError('Expected 16 previous verified cases')
            for filename in RTL: (WORK/filename).write_bytes(z.read(filename))
            src=z.read('tb_qwen35_unified_quant.sv').decode()
            (WORK/'tb_task2h_serial_io.sv').write_text(instrument(src))
            for row in rows:
                case=row['case']
                if not RX.fullmatch(case):raise AssertionError('Unexpected case name')
                dest=WORK/'vectors'/case;dest.mkdir(parents=True,exist_ok=True)
                for suffix in SUFFIXES:(dest/f'{suffix}.hex').write_bytes(z.read(f'vectors/{case}/{suffix}.hex'))
        require_iverilog()
        for lanes in (1,4):
            cmd=['iverilog','-g2012','-s','tb_qwen35_unified_quant',
                 f'-Ptb_qwen35_unified_quant.PE_COUNT={lanes}',
                 '-o',f'task2h_lane{lanes}.vvp']+RTL+['tb_task2h_serial_io.sv']
            (OUT/f'compile_lane{lanes}.log').write_text(' '.join(cmd)+'\n'+run(cmd,timeout=180))
        (OUT/'simulation_logs').mkdir()
        results=[]
        for r in rows:
            label=r['case']; match=RX.fullmatch(label);g=match.groupdict()
            n,k,d,w,lanes=map(int,[g['N'],g['K'],g['D'],g['W'],g['lanes']])
            qlen=16+n*n+n*d
            cmd=['vvp',f'task2h_lane{lanes}.vvp',f'+L={k}',f'+N={n}',f'+D={d}',f'+MODE4={int(w==4)}',f'+QLEN={qlen}']
            args={'A_FILE':'A','W_FILE':'W','G_FILE':'G','Q_FILE':'Q','K_FILE':'K','P_FILE':'P','V_FILE':'V',
                  'QG_FILE':'QG','VG_FILE':'VG','QUANT_FILE':'QE','DEQUANT_FILE':'DE','CLIP_FILE':'CE'}
            cmd += [f'+{arg}=vectors/{label}/{suffix}.hex' for arg,suffix in args.items()]
            log=run(cmd,timeout=200)
            (OUT/'simulation_logs'/f'{label}.log').write_text(log)
            results.append(parse_case(label,log,r))
            print('PASS',label,'serial-IO cycles:',results[-1]['serial_input_output_cycles'],flush=True)
        results.sort(key=lambda t:t['case'])
        write_csv('serialized_io_cases.csv',results)
        pairs={}
        for r in results:
            key=r['case'].rsplit('_lanes',1)[0]
            pairs.setdefault(key,{})[r['lanes']]=r
        comparison=[]
        for key,pair in sorted(pairs.items()):
            if set(pair)!={1,4}:raise AssertionError('Unpaired lane comparison')
            one,four=pair[1],pair[4]
            comparison.append({
                'workload':key,'baseline_speedup_task2g':round(one['prior_task2g_cycles']/four['prior_task2g_cycles'],6),
                'serial_input_output_speedup':round(one['serial_input_output_cycles']/four['serial_input_output_cycles'],6),
                'serial_one_lane_cycles':one['serial_input_output_cycles'],
                'serial_four_lane_cycles':four['serial_input_output_cycles'],
                'readback_cycles':one['readback_cycles'],'load_cycles':one['serial_load_cycles'],
                'compute_cycles_lane1':one['compute_and_handshake_cycles'],
                'compute_cycles_lane4':four['compute_and_handshake_cycles'],
                'macs':one['macs'],'weight_bits':one['weight_bits']})
        write_csv('paired_serial_io_comparison.csv',comparison)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(11,5))
            x=list(range(len(comparison)))
            ax.plot(x,[r['baseline_speedup_task2g'] for r in comparison],marker='o',label='Task 2G parallel Q/K/V + no readback')
            ax.plot(x,[r['serial_input_output_speedup'] for r in comparison],marker='s',label='Task 2H serialized Q/K/V + 1-cycle/read')
            ax.set_xticks(x,[r['workload'].replace('K16_N8_D16_','large_').replace('K8_N4_D8_','small_') for r in comparison],rotation=35,ha='right')
            ax.set_ylabel('One-lane / four-lane cycle speedup')
            ax.set_title('Memory-interface assumptions reduce effective parallel speedup')
            ax.legend();ax.grid(alpha=0.25);fig.tight_layout()
            fig.savefig(OUT/'io_sensitivity_speedup.png',dpi=180);plt.close(fig)
        except Exception as e:(OUT/'plot_warning.txt').write_text(str(e))
        (OUT/'README_LIMITATIONS.txt').write_text("""TASK 2H: RTL-verified outputs with serialized input and readback accounting.

Verilog compute hardware is unchanged from the successful Task 2F archive.
The testbench replays all 16 cases, serializes Q/K/V writes that Task 2G issued simultaneously,
and models output readback as one result per simulated clock cycle.
Active compute cycles must match Task 2G exactly; command/handshake elapsed cycles
are measured and included rather than assumed identical between testbench schedules.
There are still distinct DUT ports: serialization is a scheduling assumption, NOT a synthesizable arbiter.
Reads are combinational peeks manually delayed in the testbench: NOT a tested output-bus RTL.
The data arrays remain small. No external DRAM contention, capacity, bank conflicts, burst protocol,
clock-frequency measurement, power measurement, physical area, TOPS/W, or full Qwen inference.
Further RTL design is needed for memory-interface hardware and pipeline scheduling.
""")
        status.update(status='PASS',simulation_cases=len(results),paired_comparisons=len(comparison),
                      min_serial_speedup=min(x['serial_input_output_speedup'] for x in comparison),
                      max_serial_speedup=max(x['serial_input_output_speedup'] for x in comparison))
    except Exception:
        status['status']='FAIL'; (OUT/'ERROR.txt').write_text(traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        (OUT/'status.json').write_text(json.dumps(status,indent=2))
        dest=BASE/NAME
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUT.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(OUT))
        print('Results ZIP:',dest,'bytes=',dest.stat().st_size,flush=True)
        try:
            from google.colab import files
            files.download(str(dest))
        except ImportError:pass
    if status['status']!='PASS':raise RuntimeError('Task 2H failed: inspect ERROR.txt inside ZIP')

if __name__=='__main__':main()
