#!/usr/bin/env python3
"""Task 3F: matched-operand 2x2x2 precision/stress/lanes gate-level power study.

Compare W4 vs W8 with *identical signed arithmetic operands* at each stress setting:
W8 weights are sign-extended unpacked copies of W4 nibble values; A/Q/K/P/V,
and reference raw accumulators match. W4/W8 have distinct bus byte traffic and
GEMV output requant policy, so differences cannot be attributed solely to MACs.
Two stresses: frozen Task2J normal and extreme W4-derived stimuli.
Same exact Task3B mapped netlists, Nangate45 Liberty, Task2J Verilog RTL/TB.
Eight cases = 2 precision x 2 stress x 2 lanes, 16 RTL+gate simulations,
eight gate-level VCD power analyses, fixed 100 MHz illustrative clock.
All estimates are pre-layout and *not* full Qwen inference, real-silicon power,
post-layout Fmax, or calibrated model accuracy.
"""
from __future__ import annotations
import base64,csv,hashlib,io,json,os,re,shutil,subprocess,sys,tarfile,tempfile,traceback,urllib.request,urllib.error,zipfile
from pathlib import Path
from datetime import datetime,timezone

NAME='Qwen35_Task3F_Matched_Operands_VCD_Power_Results.zip'
WORK=(Path('/content') if Path('/content').is_dir() else Path.cwd())/'Qwen35_Task3F_Work'
OUT=WORK/'results'
ROOT=WORK/'input'
SIM=WORK/'sim'
CASE_LIST=[f'K8_N4_D8_{stress}_W{weight}_lanes{lane}'
           for stress in ('normal','extreme') for weight in (4,8) for lane in (1,4)]
RTL=['qwen35_gemv.v','qwen35_attention_matmul.v','qwen35_unified_top.v',
     'qwen35_requant_dequant.v','qwen35_unified_top_quant.v','qwen35_shared_io_top.v']
EXPECTED_LIB='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
EXPECTED_NET={'task3a_lane1_top':'24b7e9d553a754cb0e0245b60d4067394f3922856fbe1972024cec4f60edf5bf',
              'task3a_lane4_top':'86ce8a7c9b8f60f94ba6d66fb5dd8b5312840fb2c701e418905f06004c96e8e3'}
CORPUS_SHA='eeded1f50bbcd04226e45c530dcf55214f4c37e1211d836304c73d19cf1c9fd4'
CORPUS_B85="P)h>@6aWAK2msP0f?cb%+KW{N004g#000>P0041!Wo|PyUtx4~Wo~q7Z*E_0VRUVEY%X@KSbJ~VHW2^cpW=o+YR7V7r)yW(QMY0ZhGI>+CfP8+$OJ~BZN)OBh?E_p?RVetA&GjW$uI-9__+HWd2jjX2(AcU!||_Ecz1sF3hwpe`SIu`6d=Ng2Eb{w7!e^T6Jg9?Lqr<hk2YB(!X(;5#zJw}J34~PEJ@;2aNvHNQuyuk><m60{Ql1s5Ej6WhRc<p!DvgO%<TSg@R#DeT7?{fm~uG(a0THeiRcEU0go4AL+%}e$bAxpZ0W#T8VPbvg#&R4yHy-f__(7CLbjkOWj;OZZQ>xq<vUz{{=zFx?<ExaJ-|=Ml1#uZL|i{wJN7)~!edUAf|9hdLK(S<s8fgH;gX@s=08ox*AT6^)47@Ars9q>At_S2EC`-YBn8hly}?Y;RM;mk<ZhDU4SfMFe5W`1C~g1;#S{g!acgYD?a_OQ@afa!<tMX*@Yi3yIA-=mBamoE_8flcCo!kNQmIVpp3$Y6Dvb@`hAu;<7?fHT(ErBl;9cOvMZbE+gYm2&p%JHwPAT~7WLoP5oqP=KyJ!~5f*yXg3-mf&0Ua5g7{1m1kdTyYsGuoYOyIRrID7NAcX|5JedRnr@b=xAJ9*hf@&3*E>81N)Z}3Q;Yq*mjsc5X?g{YTo9jJXUlEzaVat=(UGQ8@n+V?oU^CHTe3M<PtH+bZD0e2Zq_eX2GKhm)(;x%Qw9co2M;058PamYJwM;)77yX~Dvf*^GoICow^1ZkkG+fmjXDC>5Vq#Y&cKuOwBw(Tg}4wP*>is4Er#{{Zb?KIF5tA?~hvogj_#`lgj4`N0eL<WcWBHU8X-(#?Gr@6l&zURjo6M5D_r?{ZY(E_Ugdg2~`V>a?vVS-{8m}xmIFb6C$=F4~@5o~E1E<&HkX#tU}_8iwDxV(6ChC-4AbGRxAH~6y)1F-@>W?ZBM!-fMv1uQa=;bRx4>qCX3j%gf43y1l5Y9jQ&1mb9NJ*!c#pG2K>P~)?OdizN1R%?Epm2k;uTOTuZg?nx}5i)gV>ej?8J*U2rZ_3ym6q=svn7x)6SBL4W!Le2xxwhx)l4IS$ktmK_<MX8CNIE#SiX+$hd|PsCYaFrw<WDt-Vst>2o-zKU72dslf9f7T3&svy{CO@%69+D@K3u5PW6RXK6bm9~xu_CwM1;ShLES4@zTpI2Bx$_!!r<QV<H)-qTqYGpQ@Lc-YfXw#iZK~+G`%epeue@arlrgVzedJf-vnS5K+pmZ#8@GH<m;>3yDloqZYWgAmi<&op%gfP&!3AGsb~1%2VKbIK>MA2PE{ihu;bK?3Gvr7@UXIT<IzjXwj_m!Fk=B+pedru?9-Ra?sz62CkjaoUHLPd82_HCI$U^%orY1jc>dfF*i4jS>ZEsG$O3vVgHYQKd#%z4L#P?C&b}_#rOYR>CM}ZL<Jq?bdqG%}k0+|J*8A9|`{Zq=6~Ri(^#J`T-?UPQ*?dS&`j8we?wfL~#PhHmor9&3rHhqBZSM&Q?N@TpA*Ry4OsCGF>el+Yw{;FxB=qxmzy;l=_H_geoGJ=xQ?=@df}>Q8@GSlOP=kWpx`ZhPR&>lIJ%$Yor`RuFqvEQ!!rUjnd9d_MAENux+u0L}MJ>9UB}2yHEe7GOiNIU;wurr6y-7v9Jlux2a8hKrL4#5!%}Tw~?tf5Z#UYefx^`F!x-GR+Ehc$+Xe|~0@l~gI(`nvXsqaLk!kKE=PEc2>Q&R)m-{nGum)SdI%r@wZX5@OV5jidbzQIsw2IX$i{Z&Yn7s<D;=Cyp3p<SbHI(gHnaU3h_t2&_HJYJ9GB!72MvljCk;uF`jNH&jN#D1xrwcj@{Nti)$7R(n0aRA@zS2J*37!SH!6>7FIkTcsV261MYCYLvB0erHZo@A}^qup#W%e~C_AeQhtwH*xlgGAF#jnqz3nGPpyN3o7t42L>Vv{0kh6v}YjqJ0@*J~4MtX{e1=|4UG6vKThc)x5Mq{Xeh$HIv$TP-)|}TcpCyW2m^Z{HB8hv5lj-ZsDt=$-}tyRF!8c?Lw0-Sr2504%asWR9m-Kb{p!^GD|&G_52m7O^MBwfG!A@rD;W9^%5iVV{4fy|C;(2P)h>@6aWAK2msP0f?aDRU`VzG000IT000dD0041!Wo|PyUuR`)b}n|cSZ#09ND%&>Uoq%T;1IV>+VrkUaPNw!5CQ@R<v1y-tc|@%OdUJ%+D)Uvf4|u`dmV4WQFN9{?DfnuyYuqQn4=@OBJ2i^pATRW-O&)184V&9r3t*eeET;9X+~ik<#QOpl4K-~X$<c#8IUA|G&u<7(Gn)bbV@UJ*g86b50u2fqFI7ipZiCj&)^O&&LB#1I-?no46zn8j{+A?jt?eL4kQSQMG=!6jS7g*eOS|IHqX%tT3?dj2Ehn}V-1`{lSxb&ED>?C$tgH-x>l<&jWU+E1=7_#Vt9nbvdB?d??D_aP2$ZE&^$_v-d(}8h+`mmP7}Tl7g#{zD4Dq&W>t_RKMJY%b>St+aStzOoRbm7=OoR5CgDMz9^eoBwWbN$LXXfSpogtR8Wy;%6)vBg`ZKz?^_RHg7T^^nxHa@I9y5q<T=N+Z;U{iWiju4*w;+K}n}W(y<KG9}YjklQ-3kXc<fMS~x6ggqkSG}S(RKZrRq1Pgj%rdNEpq-cqqEZVNl)5V;Z3tvdnjb3;S>H=#mqAS;SX~^xWWE43~EbU)qtv<b=^m_`}_XAL>!-7fBWVt_-{Lv1UM?{!}2}!(dw^K%rUIDEg-#9j<U=!)B%UlYL(;L@N^5zh9h03aC~}~i?j58yH`tSNE}B!s`HR|O*Rbvbe1Wj;Y{QbU{WTS?)*`tQX3|879~PKM0g6$BlX6J5j^v-FrTonJ1j+M%&3qT+4tYYWokC$&Bu;;SP6kO)WSbmHZ4o}z%R0RI3FREU`6Z7e(k@#_y=8fa(dQxcgT$Vcb~3M=4`jXtI_*US07R4c$dtZi_s+)=(pMrEM%6GEN@n0Pb9#NAJb%(&l~Sm8b(Z3<o0V!H-AmtI^wBf0H1_mojOW#@I#W5UB>Ky>g5hh_0|eI?sJKZvLaUcCV^PWL5Wsi2G>jqwsFmcFimJfs-z;UM(PI}%wy(S1bD&*X_4fbsdz)Xcw4bKgmj6y$*_GuKBs^|oY5R|8qAY4PG=j@7a5Idz<UJSBq+tO#Z0k59STTcu5`R?oiOeWblN=?Nqo>#1Xqb`3Nkb>lP%&_?^z59{Zf-Ku4g(M^Sh=zHe!ZKLMu+OPm21$#Ng&W`mbKRx%7^ogk2XOK71PS`yRjlc=hgscynwVO(<b8<kVbLRS<=Djn&saGDk3{Vf6+ng7!^8k)gLV@F#>}_A1ZKvb0!=B|}zpp)6f1QB*=&Lc?aKDx;O-JR#EuJR^K#Z3^j3Y}#y2W5E?qaoCaEE~XjZ;6P>w3xeh2fd`Io3V5FOTpPZAt*vrL!{f)2O8CtqUJYhjkpzrjh89Ld#coEETarOc66FwFpcxmOrkTT+z3!0zJQGI{w;une(^Ji4fTLhZ`zAYZXPlwkhUd{k908l*Rvc{z{rw0|2?6Kl&}-X))))`O5jlcg-I2f@a73h}W*a-bBloN#*Z?z2u$Bh3vK+6g=<jImeDgjl7M0M}WLQ+=p}r2Wr(pBFX}fSJ+KD3@x69vP#yC1}_=*g=ZoY0Es2WI|dO~weW5{tDN8Lu!laeDm%hin$PC9qoz2@sit~>hl?GnuJw4xwOiHx}()(~_CIBr~{+v{%Rb2t9!1a7IGBb)V?lFOe<5?td)2!0RD$t@1DDVp6R!8}Wov|ya^_)L!<I_Vnce^}5(nr+N^e%Hih8?a<Uu4>aH4c(Hj<xC_wcUV&|JFtPUm2XuW7C1)Zt)?l{8LQzB9iTx%wIo2E0B40Pu~HPV@>WO=H5tjYW*aFvR(2pPInBSFl{kbg0ajJ?>j(Sk;kW*VU-Hn;G{+9bl)<07Lor{-+nS0b6Dd;Bl6;ob)6^-uh7@ZuT~kFnN~x5dw20P*9laAh-)zZ?^5Ii^(-#4^Cexr9SLvUD&J?2y@f$tG!Z~zn&uCmu>Rei{a<Z`4x5R{ZuregQogvXzEgagK5taH(ZO1Uf`+%@LAbbxAqY+L^sL*YLJq~UdsxNfV(^kFOW~zsd{6@0t@O+Uj^}H%R2fcj>u$2UYjqK=UHkVP8H`XKAeI?NU4{sTXw9_+XmM9;>xhKC`zvrHMdhHbZk&NBuDPz*L3~;v7R7vi6<+t_sL(MM>?P9rav-3`fJ*;LqVpWON!_F}7V5NOqY5l|&&A@JF#}CHYGEeV4p`!<9`5Ci4bK~GFUzF?ZVe4nSW%HD6Eu>R|GsR$kI-n+RV6APW`u{Qg3s6e~1QY-O00;omC4yaWz|Eze0ssIj2LJ#V0001ScV%ufHD7XNadlyCbYEm;adlyCbS`$CR9$b{Fcf{~SKNn51(pEeGlPz8n)bK{v`Kxas>mcxYR$2O?ToQ$|9#gXp(ZPBRRkfn&pr2^<7*Fx@SW%%F#fUx%`!m~NZBu%_=RM`fGkZ>8c=js5@FbHs(^?Dl85o2GenAerUAc1022u<C_aSY2QX9{q$G-&`<xmULoD+`3S9L-NCO9IFvQSI5d>N;97#w^&iz~_l*49EEo({@6)~;SkvJ~%k`p7<sp^UZ%lrE2GnT7MZYn6k3@bRJD%u6}C6uDZZ$^V)4jEwrx+542U_P5oW-zS&=e;U;Q;US{0qzM;eX=J9KUFgKQMm*qOOY^<flS?+pkMJ;6yFXx>Q*RR5s}d)+)UxtUwDf<4{kzy4aN%(e|OLo68vz86Cs+EP<^bSwmQ-=;WXNXjs$n3(B=a6=rV+mDiRwe1>vw|M!Pg9CaFjo7y5$`?TV$)MwPMMtDl6I)Pu>`$6%yP&~x00l2h2>R!nA5-3?LA3Ed8${kBi`Owoq=b`mT{cdjqqIqo)?S-|-YwJ^2?BGfm1Jhp9)MV(qUJ5{o<*pq$-^hmwuMzsiI&WZxtw70_fv*2lHgA0X5#RlHPo8v;)k>7(pMm_y$!u|wT+mYAu=I^DnWUHfx)ZOOw8b&?%0Dd!GHuYVgsoEK3=OnW<F6&#EzPr-NWW1P%Jy@^T5X>*IRC|#;R)@>KbhB9|!trcr_}GUn&6ud1s_jNDYsadZV<~h`UD0#E$E7;^`dIJc8~_hZfSjQPtj?1Js~U<o7*MXMOL`6d^Q`{MXfG2SlT|(IM0GAk|F0Ualjn3J<Tc8lVfJ52{aW>%=1H_|y4GQJj@@bc=|k5#Ztd&D9yrW*y!|@=08mQ<1QY-O00;omC4yaQRO6rO1pol}6951f0001ScV%ufHD7aRVRB_;Uukb&bZ>AjcBNN)Z`(Ey|39DNf&nevsdoHGlg81u0Bwh$P5MaM6(|aUkr-RBEXg7r&wYIN-I0_m$+Bu-0&J1I$M1N&JDz$yxaD#NgUd6J>sU>N48QTaNH`$FcoK=HnOH1^R1Rc<2kYJgkHP@vVxDB{r*odBB7kWk6{Ja~x(7YfHw`7MG9qPw!}}xy)N65G!QU^hKK0(ezU{sH1Oe)arOLPplNkIY6H@EAu;_65^e$8o#_3X_&QJ+JZAmO(IM9@2sfa|j5f=A-kt#Hau>C0UXIk9{A_rV?;F&<?Nhp=bkd4Oym>nTJ8R@TmM7>X<C|RKeV0Uj7^Vk<!;dKHRpD%kaK3rVEJPAbPK%BtcG9yQ1iAwy$EXm|v&H2A%^$QUxek~MkbB;FaE#q!ce2I{Ym57JOo}8kEffpv8N>ccZ9RNNl&-h#@a%Zf>1mCZ{tBcQW|Cs~V-rJA2?kNo}uit&Vy>SPQ7D5K^=H+`L(eTCPmF9nQasBef9UXLxYU5d0h3FSQn&Bx+<;Bi6Z60{qQQM?1{j;O5njuM>sG2<UA`ws2bemx%!pT&5q4aQbqXq>hBrnB+G&nHDqx6Ds-h^~aoOEJ5R^EIWsW6Q~k$DT+cwpD1&m-Y2PK^RQ%Ny<TO%R_Ut5jiZV)DqnaG>x0<G{du@4(P~?ZC)==fJW1shg`X@wJhX@XXEl%7GKtn&ZH!8|1_1t{;VIcWVcCOKF{~hdSOH_Bo_&5`*H|M5vvfAQm13*)E@I49W__U{k5EMCW^jgo&dmBFmDjk&=~Sq(u5M?B{^lPQW#u5oWfdLunhL6l)R3AkBlVLN++uSK)*3bS_H==G^!EWErbncI8#WcpN2)1@eJB=#2A&ej7(?T_>c7gs%$?Uq=bgD<W$31!7|*vgImWMp6`ka*LvxGbEPS6s44_sV+>U_(5dheTa(la{1x*4VW4sjT*gE?Pp`J4FhmBl^(`6(E+XtqsPHf2Od2FmWKqK7xm(at|grg{P@wPpx>YXE6<+NgDq)Wo}Sp+^h*uH|E*!vssZ1>)NuT38^)U>GI6Fky<`S1FdMg|ZJ>|j&*l@+p6$R{VaxVY)77u*s&B1TStCHpF30saq%<j91!c$mp&j>({8m~$*Q?L9JF9Los=1WmB;HgZRC-7iq6A#cS!5`RXO3kg?Zj~5q#<!|^{}|#njmy{(F$?cfKhfz4Pt{q`^03og$UapytO=CB8!Q+HNtOb$l`RoEqYRtELcl?mPA)hniFidv5a-Cp<cs?V#m?d8O=;yJ6#=%%tR#3Oo+04&~b{m>e?`2dCWOo8!#*n9H*<>52pVy-KgOMw$Xqc2*V%p={AJvf1DMrW5vj>CMh$ovLSi1!SVqzSKAC$otA}dr@`zSMe~+}<%2Ri-ZkDzuv$1)!rgUs0j>#Az!yn|D6~cg&x&igEMe{42dUp6R|m7pyYUu#K@F-Rb(BR5z-%voVO69KFlzxw_W~GIMd|=)3&6u(0LN94I>18<fKA+*NSWT$>9XeKvS7UxX7z;zE3}!VG398j=CJxglbT93V~wi~Vzzj(>a@&A*8_QJjfPPh$>`4(3EfPxVpJBh*Jys7nmpVzkE}97YSBxwV${*v?4`(~6<<sEi=~Ma!9;&l(Z^qmpKUZX6%Fq26ErTY2=9R%Hd5#*I_`6~|M>1`yy>&c3v?#u?vVP5aYek=+@8Bf<7#_LD}{u>o>XARx`!QG#EMZBDs8a&@@(30E>YBaY|D&%kz|M4*LbCQt8_AlO`@gSxwFfN?OpfBTTF$=$mFWC+w^W7OKstII?BD_Xg7PI*%PnMcVRUg><%uUqeZ2@ud}n;q;BvGN+DaSDdRS&lZw>$?}O3zdcFB_^7ZFWr@s2LRqbh`F%3P}4*BO*vxa?4K&M)!S_}xpJx9)pj)ojA9X@%wDJTwh&GRw6@n=3I5B>vCO9KQH000080MaFbUARq^m|6t@0L>8q02BZK0C9I^ZZkDsb#7^9X=P+zbZ>AjcC}b-Z{s!${+?gK;;>F0e9cRH+mP1VinSPuyQaN0w+$#ZLyeWhi(@;slU#xO@gpT!R$@Et2Fz$;z40MMkq?!2yD;YY0tQz@SjXWs6aoC5JiVPHagilaBr@P}0Li*Y*9C-eA+jl-h?7pY3pd!CWxNnM<RazN0`WP_i!h$SFW0xfNl{)DA}+!tmeMl>T!<_dQLZp<@9%ycUyjB@DCS`f_&2&61BZOhGqmOQ@@L>##-Ck?lLE)5>nM80?|4F(JR*=v#Z#0_7Qo^J@?=^p`RDEucZc?L^9hge?YPn?!rIQ0NW5Jpfr!wwsmMf38^eKhBw)1_@##BX`@}Dj6yC57;6poI3Uq|o(0l*(@(-{7t=lp`^6x&4z3<znZ$|f@#t+`0Z3V*n57!^tA!xzX&FujjK3tBjAH1`Uqc#!7be`KV6EKMuE@XM($8K$E8TcFYTTq*M><@c?%K0R90nec4(TTgz_ddS=YwW_nyZ;8er(PIKggSskSoo2MXT`jxU@OAeyzs-^#~qy2^?ygwxmc0B3v<B(KM0q#b$n9zTjB0%en+x2!-F7m>##Hx@PfA))eNX7TQK!(BkZaLan%O4YQ|Z#;4Ip37R@+m3r^aGlQ!dQT5vXPIGbi1EtZLV9cc&4C7PAwnmnAv$QO^NeQRljrk7@722bl8*(69}w2cB-WLc8cR;d7wIOYXLcuk$wgOL($gg<$nL?U-#$tV6KS;s}kIhP_xM?8|rr~z-TK3sc)uY;ZozhB;reM%bY_jUhrJRVVhpyVq{@&f5q4JzMKQu#Bn+<*tHOd~k*pa;jtCa>VaQ}jfGN9E`v0v;bru!e^*Nm%feA`Qp$dJc&*+5MsCI5j&e21a9aRvKH%KANJ5?0|Cll<90B%z(x~u6qf?So`8arf3X256JWIW2J6b8t;_epjEpbh&UFbxj71XP@YEzExl$qwCp6QCnJFR)hX5icYS&Q_3-X2m3{c~#WrE!R5loG=bg%u-J~KjeU(`*)!bNjEYsx@nP9RdlT5CZW3okKmV}M1(@3^4m2xGZM`fEvm9VbQ((7;7iHvb3za95P#;=NE*;DnEl?@z|XQ@KOakTa%6U_MX1j{1B53ZH9k;!lD;Ynl#vku*HE1@#MOhTf-ZY5*8U0YbyDyCjCU&(8TP?joIHuM<L8!H<&lBrY7v}`=9QZcJt%}8LYZDU(3%&hj~86G1!t72Ye1&obARxlGOC_^E^Ou(qkRkX^i*uXi%vCPDYBe9*Gz%cQQD~jbhq9D=i!}J@$G?y^_t_4Pg@?WCENZY%o3#XrM_DF|B71NaTi6bQqv9e*~(4~Q`_D)va7}%;jPjyjXtJ*2jRe>$`q}4rvElO#1Jz$HPG+hu_x+kq}2P`e6)un)?HEFsQu+5&dx)ZQXDXp#oZ1dXq+Y3F5o@$|I2&oJ`!%MZ$vj}J>^b8s8gdWd{Fzw3+QMbNBDAISZx>#v}1*S%%8fC|jb{svgaa3;y#~9s?K^rL%Du(6JmOtn46HAj^1T*<V0g?=2{5?Tk74q;TW?^hR98Q59HO|l@tJsCCV&`-K7hdn2{7!Fk6{C)}lbQxV;O{p4*(e%tCme@WjdW_&khBe@VWwy{*;YP{_B5^}NV^Uk0JS!6u6^1A{c5vxD9x(O-YuOKyZj5qbib@CR$TOg>cdJbclFKLwgGltGiDs64zH>Y2Q1kQs{XkhaIaTNPEtxMX81pq24c!F{fE#hiBc5foqZH~<466^qVo?>O9KQH000080MaFbUGAA;lB@#&0G0{>02%-Q0C9I^ZZkDsb#7^9X=P+zbZ>B9adlyCbS`#{mTPa@HWY@x`&SSc&>aJs)1>VhwD1Q5$%bN$n=a`vpcn*JqHRJKQWPaS`}I4#>0(R3f`mNMIqz#q=6S-aEAmY1jNJV8f$&nZy`q|>WXDe|{Y47AMMR@zqlu*YK#qz^$;&-ync_Q+l}3GYM-owB5yM%rdbPMh+XJr&{?d~C`TV&v=b|L+BvD?lQh!8SMGK~x!b)ZIrB))((V3m_Zb|d}#rkc9CJD{?54XavM^>Wgjwx0qEF!ho>4Kgja>sH_w@gPwD6(tvoIE~mR*OQUP0mP#vN!MIrnIY%wUBYuP<+atU_tPwTaH^W&VR%Yo4?oBzeZ#mfBE*jzBR$8?c=xSr}a%_MOY9&-G4PH6W)D#u=Sre+xw^W+r`pZ^U}P=BR5Z(XAx1gj?3sGRitr?kC|R%zF&WM{g2HHIgzy4EY4ZE*N2Pzk@5XO$Gnd5x!zvN-y3z!Dx;6cfzdQhd2vxk6CEG%ZI3?roza>MO;Z(J+L}~KHJw}3w4qPVc>3(5Z8hUq&6!oxKG}><Hs_N~`^Xs|Ip-s%ecBnHcFw1r_VF@o)F$^Yc(%kgM_gbbmpNxDu5f41RHweW#x`Yfb?fRpK5Svl_a*l3_czyr1@vp2Dt$kwwD$a8mi}L7)+r{J<I9qqOF3owqp4q_RFo_-UB{FX>axhSWlpi1Ltl>4ZbjGwyk&9nlH{z83Yx@;XiB|Uel&_pDj|<nmONm`Wwf&N0Xy0&had>S(tR``D^DZvGZuR&fuHe?MHAR@xwO!RAV)R<{$Y^?6xb23Ixs;O`MW}boBA~b4nYX8bc`SvU-nWDA@DN_1C1aAeX-*axCu)Gg&+j}p4np%f?nPM2)d|WsP!4dea5;C;@;4p2P$Xda068kJIX+HCNY$O%t;(sAPW))6v)mb1}Gq%#6bjPkT`aLJd+r9K<gxq7tjWY!vwTvk^vuJ5SxwBH!cj~UTPW#%z(wFf4~fWx7ap<F6u?Tg}~45o9mkfMpu~anh3gRX}nxZ;fZ0RH6Ag{fg{6%1j}nuYmVoErtWyLxg{qYkev!2L^AskMC{1#_YZ&he==kzR6+I1xZ0L>?HzV5S(C72vR;#$pVQY%^6J&uf81f42da8J1<FFdsgnkYOSMqr*Si{X7^d;uzfnB%FxPD3C7W;MjMZ>{W3Z<KL*X35y^lvMOoF$!@}z|^c*D2G%G90G7XJZIO9KQH000080MaFbUBMCXpKJ*L06-rA02KfL0CZwsbYXLAGHPFPWnpAuVPk79b9S{EYg5}u^1FY<K*&Z01uSD8i=$)-X16$lAOS9SMNv8-4YJm<Bulb=Y?A%$*V8kjmn8!qjw(E_e$8}GPj~A-sW+jCZTXaFL9(MoNox{1GZ>~1W@;tlu4g7AE2fV5FiZNa$cn8AO=(QLAf+y}SEuI5<*jj}_xdeA1WE{!Ef39$<A3SezG|44w>SDBv}eZE?aj5`Rbj=vKK%ldtT#Bj0JwfDrY^DlvEJ!h{=#}n$eTSJ{|!HUHBM49&^xL<am=~pdk*v$)N@Cv=_Mv`?g27F-f2gjd&1ztD4)a0vFX#mO-I@E0h>+el+6Rd5w#rC@g_Oi9s`K!bY=yqIhpyX7x^BI&8fBz@Qzr(!!)Od5)Y0o6O#28v6s?}=q{tlrc*0+X<A{%7A(h!%Q7Mr$4V_Wz3^g+Gcm~fgdAubhcWhIWGsO0b~T9|GwdAqNp-@2;&CFbL_m1og3}J8G7-y8y*V}QC)=lqI<aii4rf8CTDDE26pRITndD<89hlE_L4(~rX;EHireQ?hDBEZy3jVg$Z8Q}He{sYOMv<Mi+9L3`EzCy|Er1F$QbY?g=f}qBwIXe_-6qZ~CCc_@yLg}$i1&EcIg$)EQIPlAy}HO&K$dK}h&vS!LWoVlnjw!Hmx=_U8YpNPf%$U;xH8<T_$VzSFm+cDcV8qPH){Idh}xh>0PpVY->bIoMb*iYO!79=!yInzY2EkSlFUcXr*P2NxV)M2X3U$2H*>KjVCKACrpOs1jFbWgC^JXNoRey(1NGu^aN1LYh3cv9%!(Z~oTbq$P1GrP0yPa&%QyWHyul)jnGs9uucyZYlOd~em(t87L;|-u<+ntofg^fI3x?{S;e&}FD#PR592tR4JH^{CT;Xp@6eiShDf5VJ;yn@tonbqNCLi>Cu%-1|E#}4vYzXD=<K6KB7z^*?&?GI+O8(68l%UZbz@yA4pMIdO7hsS5{iXzfCPnLK^GwFfKan+EC)&FQtxYx_!3X(@rmla!y(U4J5)Sbg#+>1Lfk^H|wSMkId0%)=+(zawQTW_Z7Nq8~7LT$2Mq3sa9U+R_Da!hdF$PKhM12#%`)$X;<6@n4l}Vzqq1XVZx&{AC4MG`!)1ZtboW(YMkvjNAgF8%P8rc7Lov_~XD(MteA~sW2%4?Ls->*zS^5X|7>jq{!?F^0m<y-g)0+W#yIPltxDV!Q7#)Yb=j87JoRuY5R5c11TyOAmQ1TyiGiIv);I$p#L!Cpp0x(w)-*sB>sHD}gjNA`%?W0Sk9SJ(`^$}@;xtTYs>1;?FuZUBx9{brp>71#Ce-@Co<6-O_e=l$Km{m-9j!{X2KA!nYHFr6|rmu7n9)0VeK>AiFI`Jokd)Lucl`x?>*oOE%+t7!Mym6NK{JLL41UPgH)1>#lIUpeacUG1IIsXV^fd3WxA7DzB-k$nN8i*`$EvM1k~1@_2<J7X>^uVhj@7-VtavYGKPux<q+!{h~ysSqRgMX(N>^6*~kXHTV`y>0y_YK62QhryS<II$Q(D4?*wH}@~U{KDbL2eGHE-A<iaD-1bp{N2*(Rp33ASrvWl4WwY88WIL@z6AYI7?n&-$wG7C0-snbB6Fk(2nC8K;ba0zBpjuQXeo$CDxwRtvydL=nHrls9`FK<Q?iJ|zy)6D<TxSL-C;w9F9%ExwVXdJr4h(4mvzJOlE}B7l=Yjli!<X7^B<R=B`4}z5xgR1&as@F=#ph-H}CVXs{~o+Wxc>lJ<BhcfV@k>l9(G<+raQ*Bl2enJba0QuK@E4`di?gJDhfYhWYtjcuC^H$w?fdXnJfd)UJ+xLhb36@3-a4TXH*VI+|=@+^vjzbsW#cODH)?+T|!#&-v&;=Tq-UlOojY_#C%7Z2$PNyk_8<0c%p2WtaiN3~KQ)KF4+Jt)z2o{(g22=bo&qJhP~!_$`N8NT_C-f8@|^GtDnK)bx3p!yJ0tO!F#-ik_$W&m4NbLe9c=rtS-<7U1Wr_J4lL70t4yl@!0+9ve3WA+i*0wS}Bk@QTUZO3ah<v%*1UX<)lua|`+N#g-ESuG0b693);CB>4qYhVVRKBrzl(d3_59Z@X)HhxLpP7{VAIMP|(g13owSD6(vl3#=G#v-*UfpbVC$(DvB?Zn)@cr7g&7okIEnVcK6blQ~%Eh(SIPQOMZok|WvA_Qezj?w*wE2wTRc0sn(?7Q}o#9=~vi1Rb|zxWPQggic0EA^$FiJ!%IH<-N9qQcBvZ(NZ&7rq^<O)Qli14_N#GsJ!@71G|t_3Jx1AYG7Ph!l=*_)tKd@k+lv1zd5J@8p}$^DxgT#NhFX_12mUalvR{uab@bRrj^%VmZ`-wqE@OvJX{Hrc-dC#7pfw~XbzDf(^NcoT)hvuKKh>SZE0;;!C(P#NA<Yk?mQVc=a|8w215gkMH2>yUxU&Gl<DhGb^&GlI+Q&?nKz>tH7GqmiOMJ|0%}=qsz%P$!j_(&_*Ssk+T8?s+2zmtL#4QjkzticUA)0-COn$tQDPPfR_nz}<b>r_1HjL>*XH>pq}qkBk8c9W$}PVy7T{`VBk}A*z_4HWh=5MBFFy$w{p^##Kw5h3w*W-@r0s*EI=}88v5wa1_BhVcX9Bjo+vSUu{7dOFOV8B8E8;uZ%dn{o!7wV0W^=e~L?r-WPsP%K;&HE)n^VKivaQtaV!zk83k^JkViZLmpy<rTRv3Ln$mz?a>~?yG^-^lx!$vW?Ow2)1Ok<UpgL*ON?u+kcRuryYP8R2jRD(Uq_%uTlQ2w5RH?SPFZ({V-YN&?sJD8QHWG*Aqv@&&(ITdT+Wq?(e^XBsA_?(oIveHf0>-iN$!iu9g2_4EM$<C^Dt5<(<%EZreFfR1Y4*7~j+^jA*v7(4NSPl0AD}|VkuoOCq!<2!gBTC@y3*#pSxxHGkjYVqq5bgB~pY`$*_2E0`;6NHoZDkZ(@KW`&R7kiD#3qolsNeER_4@O+C<-rd4R%YVm)1*4EL=7$ORSZO6|Cw}7p2;wY+#F0MV+v@WnCR#Ut_-d`S@f=t}f5dPX0}XXe9>z4)FII`|+)SK5I;cFF%mk9;))nHyX^wqZfF|sNWLx0sfV|^*>Nc0|XQR000O8(j|gjxR5hNApigXFaQ7mC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b1^SLE@)+VGfv~OFyJyU;7T^&G6%8^LF_ab14tUDfslbANEWCD08mQ<1QY-O00;omC4ya4S;+w%0002M0000f0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)u?!E@)+VGce#XFeDBcATbQEiDOC;Zzi&K0~{*hQU(YS08mQ<1QY-O00;omC4yZLZ=SGi0000$0ssIh0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)u_#E@)+VrI1SwfG`L|_nv0@iSa%N_dkL{+NKsiP3)#G%nT3!eJd9G!C1sz>?$wN%s%C%r_LBsjNE|=K~RC5L?s^boo9fpc$hvLHi<OlK|M((D<13^JLb)l>!BjL)BV^mjD2jM>vVP%sYBBV2T)4`1QY-O00;omC4yauC318|0001x0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)v3hXk~acjKK}SFbD(xOhZBxlyPEI_8*~1P5t3yol(89A>Y-Qk~fIPW&l!(6J~Bg!>0U%*UGY1rfhtHkfWFE<>>$Ugn+)}1yD-^1QY-O00;omC4yaK7HRr50001B0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)vFlXk~b_Fyt~$<1#ShvM}T_FyKl{10i!T2@!!yL1ZlqK(as*h>XF?K-$4<h`50PR1J`kY`_HoP)h>@6aWAK2msP0f?Y6OrC}cc001xm001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>ZFHkOMWq3<V<FYW|vM_{_X=z->X<P<i22cdVHsDG&0C6D<08mQ<1QY-O00;omC4ya~39{uf0001B0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)vXrXk~aaPvbI9<4QK*GB5-oAj3S3%fb*uLbw(NATCf%8cZC*PJ=NZdM#iYjltpuU<ObG08mQ<1QY-O00;omC4yaONal=B0002M0000f0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)vX?E@)+VZB1JWfG`aE&uO~(Xg!XKz5fwxwy`1zA>`2#Ss)5O$P;0E(#2?nY=zJp>P<Lg8=9!lE33>)hO-Lz`LSk@l|w&Ym3iFrvaRa_+wlTWO9KQH000080MaFbT^5YHyG;N90FVFx04V?f0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgnvQAaLlWq2)&%MrjJ2t@BzvnZLEaw4+*mk<JSVP`*&Bp*y^@##=$h!dj3<>(oi45l-F2U$|2SgtkSvb@URKEOE&=vLz1R=`*2XMTVk0sH_^O9KQH000080MaFbUHOM<l`{YU0AK(B04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgnvRxW5|cuO|mN;cp!Fyu;012HThTre_D10e__8BAIjf>fG=1%WDoT7X;wuoiQOVne8D7BCY4P)h>@6aWAK2msP0f?XK~_gZQI001BX001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>ZFIGn`Xk~a+j@=CaAqa!tou>ZW={$ON{}B!aHJT8c4=5$chUA_6EFp4=Ps%~w!=kN@s^kS0X_zF^L_qFFY=%tnUiX9OOkTuJ5Y%<RS~#~dP3$}(^l0UsCyYF5m~i_@9^LZ0Me|9Aw3SDke^5&U1QY-O00;omC4ya`pS40d0001B0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)vpxXk~aUi?I;^F${xxrimL_UP$|o5P$AVIEd(Aqi_ZZAEqcVi>8O#pomC_Nq@M@H2u6o@8#F*;y;_i1yD-^1QY-O00;omC4ybJkTXRg0000m0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}G%rCeXk~aaPUEsL;4(1aN;cp!2eJ)8>@*kyNE)Yskbxmc7N`aQP)h>@6aWAK2msP0f?ZTu$pIYz006)M001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFGEExXk~aaFyJyUBn}xMF$}PYV@eTkCbD(|94g^b1_%)VP)h>@6aWAK2msP0f?W`Ap0I5I002M&001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFGNKyXk~b%kV_7LFbG8Vo@V-q@jeLmKY~KqrWQX<?4~cw3=jZ)D;E2~Sj1lJDlgE?KINsS&KOdR+<^)~P=TC8B_8sfXMnAEm_8dei8SRwJxL}j9_$!9=FODrp(47|{n#*!eQclWbaoY~L(>TdP)h>@6aWAK2msP0f?bFua&$%j0058x001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFGntDWq37=!41GL2m}92LqZgkabi^VAE8N2{o!PtQN6Jt-_@9sH;Be&08)w*W^O{mru>B0%Cc6bY<z)`qnGUE=>PeIfWG7fP)h>@6aWAK2msP0f?Z@5Y5Fw)003YB001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFH0_HWq7kN<T6g<GBD(_Fyt~Y;7UsaA#*SZ5rIoVWGxIpvOp4ujKRu4+QDpyxPbvw4Umy+zy$zMO9KQH000080MaFbT`*mxVIKeh05AXm04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyP%da?cuPy;vM}JXFocq6X<Wu>Tn1nUPz1y_;7T?CaUl!<P)h>@6aWAK2msP0f?cEuvgI-W003YB001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFHtUNWq31B<1$X;N;cp!Fa#kW!#s`4!VpA4xE2N=E>KMxOdP^agE1g_Enpgr!QuvB22cb5P)h>@6aWAK2msP0f?a4x=8R7O006)M001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFHuD<Xk~b9O<M|pFbw<8X}bAnJ&uaK{}F7qu_6c|<k1pYAPPUo6JdMO#b||Wh0q)7O*mv5nyAn#tISJ=vkLh6v1X8!LqA`YdEE1|t?L8Z@d8jw0|XQR000O8(j|gj7L2>QO#lD@kN^MxDF6Tfc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b2KkeM=oe(crA>}5x^h_MDJF!D4CdYBC`FL5CU>xXFrc5A53ZS=}>8i6QacB=oy&|rZavASyH4}t~KAXyvpD{z&Q%&R^r}Pz*p#Jet;bT`~Xl(0|XQR000O8(j|gj`G;ziGXMYpU;qFBC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b2KkjE@)+VOE%z2HsCTa<Vs5eF)SclFfvX9AqXQGOj;O%RGNbYfhvJofLsHx7ITPVL#SyMFcSb!O9KQH000080MaFbT^R=VT513Q03ZPX04V?f0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyR!1&qWq4JN-3<UC2!r39rvBXNJbHHj5e@}4nh={0C?&~;<emI1A##dO%0b@4qOFdq<OLRKm?Y9fK<-9thD`BZ_k-w6Uc^oi)OEmGIJYuQ>^vg$Xyu(Jj67<XaQjFe-SWFd^GS!al}DU^P)h>@6aWAK2msP0f?c4WwL&@o003YB001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFIO&TWq2)%u@L|<41;>6i5pp7Nc)cvf9^{-i0ELWa0Uq<rYJFsria>~h)9S@f4Ivu{k%i(<=5=uKbyk^P)h>@6aWAK2msP0f?c?fGesc)001xm001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFF`J7Wq31A<FYW|GBDsuHsCS`vJFA(G#CR&8mEDffgwm1s0IK~O9KQH000080MaFbU7wWQ#2f$s0KfnM04V?f0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvLq#rVWq30%;4&Zy86q(ZVO(T3GM6ASz~JIC0nGt05dct20|XQR000O8(j|gjDjfLXegFUfKmq^&DF6Tfc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SOMJ{M%c%_ih4S+BRME{-Uiq*JIMc97?ZH1;<6HVl&FUJ+g0l5f6c`;+qT$`9evq4A(<Kkv9v({hkAu?rU_aukd?1I$^lX(QOfwElTz+H>|!uaI5fgK-&UkBC}=U+XPF!ZC+!<iVqn>l(=geJNl7l!+sa?f?Ubc*`Y@qisrO9KQH000080MaFbU5F)ebVdLG0FVFx04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvM=oe(cr}c{4Ztu61OH4zLKKv7VpR4Yp-D~s;bfgry|E$R)tHhuh{k3BQi>C1ZbHMR{DjxavR0;Se1VXom+a-}|M`S~zT^c^O9KQH000080MaFbU1Sz%`ZWLm0AK(B04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvOD<?-c(X9%GEU<%Fyyi@<T5beN=pMFb1(@JflEPTEet@iKoW?I!OB3|!EA`QfdNzvkdbV_1prV>0|XQR000O8(j|gjFkPi#9{>OVFaQ7mC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SaE@)+VOH1RjFyOK<gpz4#T*hf!24DtI1jIJrN;Uv-Aq)UeO9KQH000080MaFbU8D)J<uU*O0AK(B04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvQ7&j@cr#DqGEU=4HsCTa1R)^9JdMl35JW<_76u?LP)!<49Kue6F(7&^U>c3V;s#&_Py_%_O9KQH000080MaFbUFrC+!&(3U0KfnM04V?f0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvQAI9jWq56kK@xx<3<K}`nikaZ9TEEfCrBAbJUEj>nxu&+lIf0Sq@fpLc%=`nw2n9YjEo4WQ8Zu|=94(GKRl4Ix~!$^5?^azG=I-hkS&IOzEbETAIZ6HopNvkP)h>@6aWAK2msP0f?XDjySq&Q0058x001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFHuJ>Xk~aUjLQ+gAP7Y7R<kIXm~tYr{g)5|a$#pbk0c*VY4Pb$X^0b|#O3H2nGB{geg|1nq*$&s-?F^Q;6A`P3g}ki-d4a@=x2U_9Rd6RP)h>@6aWAK2msP0f?fHCYLznp003YB001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFIFySWq3<A;7T^&GBD&yO9L@1AY3pqP6HtbBN<Fu7=l!qg9U*qfm(oE1F#lzh+;#iX%;XO08mQ<1QY-O00;omC4yZU2KQQO0000W0RR9g0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vm}E@)+VRgT>a03is2-<_uZ-03`ecK;C$1vQ!wn-3@@$%f>e{461IiciWx-ov7;j;iDZ7HOCy(nLV+Mr?*m@m}|X=uBS3P7u^}z*;!BGEM9}BJ^nGohOVuYM5~QNFLqtyG8R!hqRSPoPSVD0|XQR000O8(j|gjJ+@)bO8@`>zyJUMC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^ShE@)+VRgSR@05J#yd!})k01L7I2p^ju<)tgo*^ppc6@goYIP;Nd00#nkEXjQb64P{TEk!MBh&f(2ZD>*}{`5nS_D^zrOyvJ-VCMr+O9KQH000080MaFbUAT}lMIitH05AXm04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyK`v-zcr#ApvM}H>FyKly;4%lY4MFTQ7z0Qer-6`xAxIXe1^`e?0|XQR000O8(j|gjpOoFi8~^|SzyJUMDF6Tfc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b2KkQMJ{M%cr!5IG9U>VA~6hMTx2#fmmo60;Nmg?%>ghG08mQ<1QY-O00;omC4yZl9QfgW0000$0ssIh0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%rL&E@)+VrI67LfG`L||DEQF)woVY*nb3Vg{E2)P2{I9#}&u{xd=mfF=NnNo0vkgK}ZJU;$|_k)?e-+GG%4=B!}4Sg4GF=c?7Y6vRvW7U5ov~_~f~P9Up{W2i6wnUp<sC^rO<lnHavCIeJipCb}ONhWngy&vm<Wiu%&=fE`dv0|XQR000O8(j|gjh$V7#MgRZ+kN^MxC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b2KkUE@)+VHH^Uxz%U2{|4c(d6qIpdRQ4aCNlpFXWSvpHu_52pn36Y$#%2IgiW6pTLc^x~gxAWlR;Fxxfsmt@?B(eH`GkPJ<ONVm0|XQR000O8(j|gjWEN@qH2?qrU;qFBC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b2KkYE@)+VvoPc`PUA8#<gzg2GBDsuO9LTuFbNTXOF?8U3_!9#5{Qh!%0Sw|Y>2pl0aOi;k!-*P08mQ<1QY-O00;omC4yZrU8P|k0000m0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%rvtXk~ayOXIRI;Ic4;l4)sN#%WvzU<ObG#5UkcHUM!U3;<9|0|XQR000O8(j|gjqzSU+G5`PoU;qFBC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b2KkeE@)+VGf(3(PUA{8;4&}-At1v%jmyFiL_)Y01|Tj_O&Uxb!cK!RAbKre8jZo?24DtI1OQM=0|XQR000O8(j|gj>G-h2S^xk5zyJUMDF6Tfc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b2KkeMJ{M%cx{bA5`Z8K1MmBq7S!?`5&HipNEt^wIFmz~q=_h!>5gWkp%-F!r4O#OjyL>_j0mYwG+-CzlQ^<JJdm)utflJ`Uu$4Af6r2oErx!+Qs^Te$+>Qwa&QAsO9KQH000080MaFbT^5YHyG;N90FVFx04V?f0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyQAaLlWq2)&%MrjJ2t@BzvnZLEaw4+*mk<JSVP`*&Bp*y^@##=$h!dj3<>(oi45l-F2U$|2SgtkSvb@URKEOE&=vLz1R=`*2XMTVk0sH_^O9KQH000080MaFbUHOM<l`{YU0AK(B04M+e0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyRxW5|cuO|mN;cp!Fyu;012HThTre_D10e__8BAIjf>fG=1%WDoT7X;wuoiQOVne8D7BCY4P)h>@6aWAK2msP0f?XK~_gZQI001BX001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>cFIGn`Xk~a+j@=CaAqa!tou>ZW={$ON{}B!aHJT8c4=5$chUA_6EFp4=Ps%~w!=kN@s^kS0X_zF^L_qFFY=%tnUiX9OOkTuJ5Y%<RS~#~dP3$}(^l0UsCyYF5m~i_@9^LZ0Me|9Aw3SDke^5&U1QY-O00;omC4yZ&wqegp0002M0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%r^!Xk~a+j<F2@F$e>Drg5483$gzQADbZMr7O_ckYHOCfm?+*^O0!)2LgI5$$bYB({ybuMJ;QHIbJtyXi_Ww^h1yKPjY-r<o|16=L1kn0|XQR000O8(j|gjJDYoDD*ylhFaQ7mCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)u+bXk~ayv*0pF<1$DDk!i+U2IgD_mRyD@Tn46GsX#W6VaSzcz?EvjWtapK2LMn@0|XQR000O8(j|gjHBHR?6aWAKzyJUMC;$Kec4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)u?!E@)+VGce>bFyJzPkjTgo2^pZW2NMDSP)h>@6aWAK2msP0f?cx~pm&D=002M&001Ze004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvL`5!WWq56nOBRG63<URc8j#Q6aRkZzk1$V7p+n57Ub>qGM2=b9$DOkQ9VkFHp4XIcparKhR~X1qQ#<WTQwR}rQ%`db^MC5@8k_i#PICo>(oV{cb~cF$L5fI0rQQuxW8Q#lq%ZdgK*Cel6gIo2d<6pF)!Y-XzCP!=PnkCZR^q<Q2OdBF15ir?1QY-O00;omC4yZ`jr5^F0001x0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFGntDWq4i8$qfJ?2n4`C)rdFcctHOp7zIA=YqD7ox#<YuC2s?<AuUJojW=QZS8c)j$CDKjvo++6OdD@fL~IHy6%J5K0|XQR000O8(j|gjPi?SqK>z>%U;qFBCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vFlXk~aEjKK}SAPfWlH;sd!z&KUw>_0+7KbCzbIXC%`7j8&I5Djm%P)9Wf;iEjr7gY+)zjvaz$$|W<g>P~msQR3IP)h>@6aWAK2msP0f?Y}FVg4xq001xm001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvP%da?cr#4nGBo2dFy}Hd;xb6&GBDsWOyV*y1tG&^E+ca=vfwfTiUS#@TmVo@0|XQR000O8(j|gjt2w#8K>z>%U;qFBCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vXrXk~aEjL8weFbo3!TaDx+vCBzf)PD)F{9#}Rh>i+jXb{3$svgww7yIyXe8VfT$xN=T6IFZ>SI+IuLdJpC`E*SDP)h>@6aWAK2msP0f?dr1mMmoe006)M001Ze004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvQAI9jWq2)(K@xy42m|l?n$T*k&rw_c{{$)1nH<6rg5T&w7dlW)Z=3kNC1oIGK^l6|Sb5hP7l};CTQNU;;2pKBeQ`&9osW^a)@VnT1fR^te6eUV?4dSFsPH|Ex=ZZLzhQ#cTy=g>O9KQH000080MaFbT}cA-+C~5X0FVFx04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SbM=oe(cr}c{5x^h_1pib6NEj_AD)e81ak$)T=Wc=di(69OY&W_E>&k*=Xn4Qn%nZn5{V)qM9dcK|BbdT*&JB&?VMvrLqtgLUO9KQH000080MaFbU2rrP2|xe<0AK(B04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SgE@)+V6^y|VfG`Zh{+cF+($IN|v;PP*cY4V>YY`J)*wmubIH{r%9b@9fqXTbZpwT`yy76qUGkru756W&1wfo@*P)h>@6aWAK2msP0f?a%RdjxL)001BX001Ze004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvR!1&qWq37@+ZDhd2t)s!28u-)r#{$!gtij+@ty<%68+U%IWOxjerhc!)B|YOu!dQ}3V1eWGjgsrpcthkfax(cCk3pAp6ly5%4RGT@c<oA>O@WzoN9I8424Bq^E)?^%~L@R-+8KVjCWN83gGcoUQkN|1QY-O00;omC4yZ?9{~zO0001B0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFIO&TWq1{g!3_W*2*CcG1~}0;4sg2v2x`(t`>AZUFq2feQ;U&kp;v_AsNz4Pup~Ck3B`=2%$xGCkLAoxv^R;wI~6S908mQ<1QY-O00;omC4yZ$n|oy|0000m0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>cFF`J7Wq3=o;4(<#GDrlGX~tXz=3EArT!txJ2Buu8KsJzJ$dzWmm1@Cdm;@3B08mQ<1QY-O00;omC4yZwP0aih0002M0000e0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>cFGEExXk~aaFyt~Y;4*-a$jA^08KANU69NEGO9KQH000080MaFbU9%RTcZUD~06+o&04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkRMJ{M%cx{kN7K9)S1ov|qkk8<81j+r6Fi%aPL(HmPx|;?>j#=EtowETQC_pxz*OYLe1*bDt7|2mmJMBwT2oZBrPje6Rf9mcUoA{7Ua|MLbPRfsVHi-&Bibz4F-VIb^-hgbRFZT&R!c*83HoK;L1p?sJ+!L_AKIghmnKuJg;=arW9zXvBP)h>@6aWAK2msP0f?Z3E^r1ii0058x001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgwyM=oe(cwNlN4FDhr1i(Mlh&SbUK>sBe1wQU;vRM$h=?LK^Zv(L*El2T<H(~r&ZNdA;lNA!PHRO#<8*frXYzizD4p2)21QY-O00;omC4yZ~ZLo1c0001B0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>cFH0_HWq2Ko!41G53<Li+jf0@TI92QHKSD!4mVGBVH~EkkZb(EB4R5qiM>PlGqddqLRSM0&ccQq-f&8n5Z*m@}`kZ`FO9KQH000080MaFbT}kC({wV+e05AXm04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkdE@)+VGfd+$G~+Tb=Q1+lGDzeyFyJyw;xaG=A;V-YBXcma;4%V=0~w}V08mQ<1QY-O00;omC4yb6Ik~<;0001B0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>cFHtUNWq2Ko$q~RX3<CdKjpQS-%SmF?e+jYtVPFS{jtXID5W-rj9@Oy{`|xsn!z;1LOs=gHReTXw&h5@Z#(~!PbWHqEO9KQH000080MaFbUCjQLEM))y0KfnM04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkeMJ{M%crA@V5`ZuW1MmBq&}yyEQCt511S!**9KsTU-{?daI#5k-oA|vYWguli8hX)KdDj{jiA>2`F+Y6Z9kr}|aYucfkCD38Xh)U=pUlR5v1l{wp*BjW@I8#WOYF?QVS?9Ob$(Dw0|XQR000O8(j|gjNdoiQMgRZ+kN^MxC;$Kec4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}G%ry{E@)+VHH^U#z#s?&|5O7=7%e9%^k0H;xZG>!Zh`rWTT<R^H@XGu%7SKSc)#V$49H{sFbgsra#z43n8I<+4UOVqNR%w2(*aOR0|XQR000O8(j|gja5NVQKmY&$U;qFBCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}G%r>zXk~a6jKL9rFbu=~nkI(Q(0Pip{|Gd9ddWI#5ffk7)S}clsiG1cW8%f518-uW(LOf1@ocX%eMAxu%5Dy|`{4&rO9KQH000080MaFbU3_VK1aANU03ZPX04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkjM=oe(cr}mP6~G_}L;sxyibWZxKG=VRwi5X9o&*9C{ncAJFY7LTYAq<#18CQ<hFQW2cs6G<a;`R@7^NkE=`l4Y1+0di>+3nnW-Jx)03A^3L{1f)YIWcYg+*QSJ2#TeQ$Y^jd8%-XcU1%m;PF*nP)h>@6aWAK2msP0f?Y=+0SZF^003YB001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgwyS1xE}comGn4FDks!2X>EIMFx`aJv5pYSKshscg0|lT^A>i;-xdSA^lH;y<IXBsR?n#f+xRoAR)a<;+gBH;KeM6)fQZP)h>@6aWAK2msP0f?YeCdu1yC001xm001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvK`v-zcuTY3GDzbxNCc5-##{#GTn3h0hACVIrd+8&HjrV+m1e+|YQbfg1QG`TP)h>@6aWAK2msP0f?W`AdT0m$006)M001Ze004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvLq#rVWq30%;4&D>2mnw^0|XQR000O8(j|gjFgD*aivR!sKmq^&C;$Kec4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)u_#E@)+VZIH_q!ypU<@2LjNCvrJ}q5l%{Of<x?%!PTYT}d#;d768<c{U&##e#cE&3+>T1&Ah<75q|)LZ;6ls%&f+R-dMx<}T*{)NhuUcaf^@vf;ctDZi$pBt{HMky6l7?*^(d7a*I`n|%V1@Cb^a9GdbK2!K~}Pr&~8obNtzR~GEVz1$m~KmP$xO9KQH000080MaFbT}zGhp+Eot0FVFx04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b1^SRE@)+VUChZ103Zkiz(3W9H|2Oh|0Ng&KJII>SrEDD2;n7f1F<13NAZm}Vf<HZ!TZOP6%w;G<c&-lZ&E~T3M>^4P)h>@6aWAK2msP0f?ZE-uyH{E003YB001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvOD<?-cpZ$v4Zt7_1OGRTgP_1TRqO0OLPI~6eJ43L`H&ZGNJJ0~Z?sTHH3#9NJjfSS3eCTFqPWR{{Huj;avrGqoP1DA0|XQR000O8(j|gjN#$YwDF6TfFaQ7mCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)vUqXk~aaOye>%<1#SkGBV;aNaQjw;4)0&GB5=p!(=Wab1<^tG6ISN8KztSP)h>@6aWAK2msP0f?caQxxPUF003YB001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvQ7&j@cpZ$%5x_7E0{>f$<Rh`mNn+H039<ZPU<Zhf3Snpv!dj{x)bSVl@N#^^E3wH;uB{VQd=Xd9?ao5Rf!6tSO#Dzw0|XQR000O8(j|gjXe^X0W&i*HzyJUMC;$Kec4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)vX?E@)+VHI2~?!!QU$|KBuVCr&z!9mD=36lf})5InfU4N;_3{YhTp3*Y!G(vcfE(GNb5h3tebIVO>Rh+t0{<39M2$L?jn*t>M)s7HkaH*8=FjWk6keb7RUXR`YnqG$b$CU~#a%@<Hh0|XQR000O8(j|gjNdoiQMgRZ+kN^MxC;$Kec4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)vX^E@)+VHH^U#z#s?&|5O7=7%e9%^k0H;xZG>!Zh`rWTT<R^H@XGu%7SKSc)#V$49H{sFbgsra#z43n8I<+4UOVqNR%w2(*aOR0|XQR000O8(j|gja5NVQKmY&$U;qFBCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)vmwXk~a6jKL9rFbu=~nkI(Q(0Pip{|Gd9ddWI#5ffk7)S}clsiG1cW8%f518-uW(LOf1@ocX%eMAxu%5Dy|`{4&rO9KQH000080MaFbU3_VK1aANU03ZPX04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b1^SgM=oe(cr}mP6~G_}L;sxyibWZxKG=VRwi5X9o&*9C{ncAJFY7LTYAq<#18CQ<hFQW2cs6G<a;`R@7^NkE=`l4Y1+0di>+3nnW-Jx)03A^3L{1f)YIWcYg+*QSJ2#TeQ$Y^jd8%-XcU1%m;PF*nP)h>@6aWAK2msP0f?b`XimzM%006)M001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvS1xE}cr}hu4!|G?L;rgkwyDJ9u+8582wR(&5Yo~oNFqW-f;Tu3heUM502lb!ri7xUt|w_GZU6ZzD<;jKURY+DfznWQXrgp_Puu-++I?a;ZF|G;-%3J2`A~@b08mQ<1QY-O00;omC4yZ$n|oy|0000m0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFF`J7Wq3=o;4(<#GDrlGX~tXz=3EArT!txJ2Buu8KsJzJ$dzWmm1@Cdm;@3B08mQ<1QY-O00;omC4yZLZ+d750002M0000e0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFGEExXk~aaFyJy6$_M~ZO9KQH000080MaFbT`)G^Gm8KK06+o&04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkRMJ{M%cx{l&6~iD51n;Q^%qMa=fT8~q@=P?uvCM^et6fPj#(A21xp_7q8pVQpO3i*F0|kgCl@<I_ibAH(A*yU_7*?OAp5`v*|I}}mn0Jw??y}*$J1M`Wqa;QQN|92~Qtt+;F&7}4(wlt(knjkKpd6a=6$pS=b5Fqj_?+)Pa#t4Y#J$`bo<IKqP)h>@6aWAK2msP0f?Z3E^r1ii0058x001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgwyM=oe(cwNlN4FDhr1i(Mlh&SbUK>sBe1wQU;vRM$h=?LK^Zv(L*El2T<H(~r&ZNdA;lNA!PHRO#<8*frXYzizD4p2)21QY-O00;omC4yZ~ZLo1c0001B0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFH0_HWq2Ko!41G53<Li+jf0@TI92QHKSD!4mVGBVH~EkkZb(EB4R5qiM>PlGqddqLRSM0&ccQq-f&8n5Z*m@}`kZ`FO9KQH000080MaFbT}kC({wV+e05AXm04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkdE@)+VGfd+$G~+Tb=Q1+lGDzeyFyJyw;xaG=A;V-YBXcma;4%V=0~w}V08mQ<1QY-O00;omC4yb6Ik~<;0001B0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFHtUNWq2Ko$q~RX3<CdKjpQS-%SmF?e+jYtVPFS{jtXID5W-rj9@Oy{`|xsn!z;1LOs=gHReTXw&h5@Z#(~!PbWHqEO9KQH000080MaFbU1%(nEM@=z0KfnM04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkeMJ{M%cr}gD4Z|=9ME~D3U?)yGjvd4PBNS*Voe(^@!wpfSRsBg`;tSvSEYgu1InfV3kcI4oE;%NVe~4gD8RI_qk;m?3zu3EU<)}x61UGD83ym~ICw<UDjc2m^8=`0ZjV5@n)y)@BO9KQH000080MaFbT}cA-+C~5X0FVFx04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkeM=oe(cr}c{5x^h_1pib6NEj_AD)e81ak$)T=Wc=di(69OY&W_E>&k*=Xn4Qn%nZn5{V)qM9dcK|BbdT*&JB&?VMvrLqtgLUO9KQH000080MaFbU2rrP2|xe<0AK(B04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkjE@)+V6^y|VfG`Zh{+cF+($IN|v;PP*cY4V>YY`J)*wmubIH{r%9b@9fqXTbZpwT`yy76qUGkru756W&1wfo@*P)h>@6aWAK2msP0f?a%RdjxL)001BX001Ze004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgwyR!1&qWq37@+ZDhd2t)s!28u-)r#{$!gtij+@ty<%68+U%IWOxjerhc!)B|YOu!dQ}3V1eWGjgsrpcthkfax(cCk3pAp6ly5%4RGT@c<oA>O@WzoN9I8424Bq^E)?^%~L@R-+8KVjCWN83gGcoUQkN|1QY-O00;omC4ya@ql&Lw0002M0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFIO&TWq37?Q4YW$2t)sS8n&s#<FL)%{|H-~m=My^CrBbfMS?dt5r;%{!~hrg*rtS{rLHGwCT;)uD=Q|=pI%sInt{?#b!eh=dQaQ^a@u`jIBk2w@ZU;8K>1LJ`~Xl(0|XQR000O8(j|gjXHL)600#g7>mUFC9RL6TZDDj{Xk}zyZ*XODVQyq!ZDDR{W@U49E^2dcZtYrIZyeVRe$TI1=vitH&y`G`g1YD>t&=oL^eFJ~@YoAWyYBAFX&U&y_nTE52{O?7AqY@sU$nEcGaT}}a7aKuezIDfjrFZ>_Ur9tfA;C>N1VaAXE@~Z`{OSj9Y4o$es_HRm*-!7d-)Ac#h*`o`R(O$IljJK&Yj(?Z`TJs{1pA{idXxWy7T?&DqrmUHI969(0=2q{rbhm$Lf1uzj%3Az0sRH-+#7R@3%L4!1b@yUadDT&R6|zzdG!6v!A|O>1M1D#MVpx7sFrsW+32d=l{IZ&0+oT<D<`4&%eA}y+q)P@xw-M*LHybFMNe`Hg~taTbtgj)a-7j_QUVaj+x*3;pKKLN&j6B_7bW6l;QTZ<L<G?4ZH1rspR)p{Miy~x!}V8b@1iayUmg^uD{CfirTC@D&615-*4}B=1cr<{``3?_2Lckm}}f{sry&)uPeXpJ_f$;9HsikeD%idu-)yCW&h*yZ})+|-|k-BY;`=M?+d<up0A(rHImu+tzTc|>l@wpo_@XtSAD)b+%*NJrW!m33)CxRFSTT?4L^A%<=CkQDOJnx7QFSDVx~S>$2dEG7w!*#T;f@pHH8>^?=6jK-FvEJR%(j{f2Ep~o;{@^t=B#h(U96>O0C3HAL2bb#>4$=$$$jmZ<3iD`65TpxhM6}MjYA(d9Sm_W?p8T!^tJJFw;Z4KP}-X=G03nIi|>{+eapgvE(c~LuDau)(NNCj8STdK9rMjr5Y_hgj;NJmKsq^o_l3Z#0*HNmEIbti%b&Y^h!PUU}G3f?IDjmyC8cH$sWRebtEHE&YW4hmR19xOPp0Wv^1&2%EOonSE1TQP8Il<Ia5ns@k#9=+}B6!s$~4cgDarU!Dnek)me}Lz)DjGo-rG81k9ZV=o)GwUbM{cDBL}_1lDUT5u{j1Br&^GWXE;z1U#XKLQX*(fpms8%E&FWpkAv#s`l$684R>^BnQl-xi;s}HRgyLcuWB!jq_0!sQL(oa4v-cuI{xw;`X~GT<mSCOY`EfhM1wi(VJC+R3$-lRyFiAsFEQ487zvS7|2pWH+~fEm>#m0n(K^xh9Oy`j8bQ<W>Kvq%Mmq8Pu!+)Ydlc3L>D6HG<SN4ceR9*V8tcYOrda0GN@?d2Kb^9>e3!d3O&|2JABi6SPU60xsFIh&W_REp8pSv=aa=x7C%}1qqI2xT5s_|Mnqbqg04=WDFuQ+byW9AT|G6|wy4!=_E{%Qs7}xnvd7HtS$yCQWR%9J4VI*oJdKvrG>!@0kfTj>56E{&vgI+(efR{5rT3G?e>sbbWyqQ|G@l`t5u?Q76g@*5J!>SCmZgQHGgX+|L2Z?g^NifI{<bY{*6`ws(No1|7^y|$NuVwwr*4BOYk=W%5`xiWIfnnxB}XxtA87G>viQm3CyRef7T;`lw|etmR&h19(o>{bFj!5n)&mBEfY~<`g$JN-U>0lRDS^b}z$i>44Hwm5PaUq+0;6e!pb%xDoNNXtkqxAof~o9KLFPs?<~j(ZvM(LLp+$LbPS4T@YNpU8SIZ;KfjiqsfWeb@G>Sq>p~Ch9Ogd1*Q@{qILA_5L-ZOz=V2wwm7%5ITIWYiORtsnZn?v*l>d;Hr#Q{K=z<x&SljMoRLn9Fh1#%R$6-&8NTE?xK8cs+y3yb@5zyp~9HS2T?X2^45qj=)*keQ~T4@|Tcd>TX^F}{T&Vo4ZUn66xt(iHSMm>;gq4rG#OjZYjNTZNi9qR}-swbZ}@r!*uQChMgw1s2H1%`*p3gEb0j3l3%@&!-Mw6hF}?Wbrlx8MBm7M?pJ)wrh+NX^6n`=s#L>aRxzkLO}pT-<#9hgbyJum;_x&X~0fhC5U4BN83eaC9|X5=F$X9LXFjDwh&TN8|8_^3yq2Hu#C6{AbXeA&~dB;7zND?Dq0#WSYlNq1^kPF98ePy$M)3WoWpF@@%BTFGk4rqp<Y*PBHH`n5iRIU%bO-+XPM|5BcZ1T8IW^$;_$k3cm@@ni^L%4Gk^#^s}5_x3HAzuVwu&U9&Dz96wz_LFoLJ?VGhqHho2mNa`?ySaQ?O4;lQ&I&pe4RP)R{tpewT_X|crCRYkE1VEn-RFOC6>xD2AjzV-2Bc<=BuA*PHSVS$YrHU|s6Wx;4XF^`wo5r;4sL-$<fs0k<!#eBzg<`z#5|K%K>L&9!@Er~D%lSVIac2Y&(g%4VVI5IK^p)?)aL~_X(i%m+#d_4MZ+u=A@xiG-iz)*fGvtc<%T2%=zBk4VLJj{nh6pR%S1REEFIt?4chdDf-9DZ{6$>IOc4qyHk;gh%j0Z>Z;0u%!j000080MaFbU8}X)i&X{y0Dlz#02u%P00000000000Du7i0001ScV%ufHD6(LbY*UIX>V>{ZDDk6b!;wnP)h*<6ay3h000O8(j|gjYb9VvwgvzI1{VMT4FCWD0000000000fB}pK0041!Wo|PyUuR`)b}n{MO928D0~7!N00;omC4yaWz|Eze0ssIj2LJ#V00000000000001h0c{Nc0C9I^ZZkDsa%FLKVQzF^WMy%6VQzFTc2G+J0u%!j000080MaFbU20V0pXvnw0QeIC02TlM00000000000Du8O5C8yicV%ufHD7aRVRB_;Uukb&bZ>Ajc2G+J0u%!j000080MaFbUARq^m|6t@0L>8q02BZK00000000000Du8s761TocV%ufHD7gZX=Z6<WM6b|a4vRGO928D0~7!N00;omC4yb<nPQTx0{{S)3IG5a00000000000001h0qYw80C9I^ZZkDsb#7^9X=P+zbZ>B9adlyCbS`#KO928D0~7!N00;omC4ybS5%8aE2><{<9{>Oq00000000000001h0nZ-*0CZwsbYXLAGHPFPWnpAuVPk79b9PWm0Rj{Q6aWAK2msP0f?c?fGesc)001xm001Ze0000000000004jiZYcl&c4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b1^SLE@)+VP)h*<6ay3h000O8(j|gjR9VRZ9RL6TzyJUMDF6Tf0000000000fC1Gh004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>ZFGEExXk~a%O928D0~7!N00;omC4yZLZ=SGi0000$0ssIh00000000000001h0XZrF0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgnvL`5!WWq43a0Rj{Q6aWAK2msP0f?bFua&$%j0058x001Ze0000000000004ji?J58Oc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b1^SRE@)+VP)h*<6ay3h000O8(j|gjWEN@qH2?qrU;qFBC;$Ke0000000000fB|_c004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>ZFH0_HWq43a0Rj{Q6aWAK2msP0f?Y6OrC}cc001xm001Ze0000000000004ji^eX@Wc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b1^SaE@)+VP)h*<6ay3h000O8(j|gjqzSU+G5`PoU;qFBC;$Ke0000000000fB{)7004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>ZFHtUNWq43a0Rj{Q6aWAK2msP0f?a4x=8R7O006)M001cf0000000000004ji(JTM}c4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b1^SbMJ{M%cu-3L0u%!j000080MaFbT^5YHyG;N90FVFx04V?f00000000000Du8!EdT&^Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)vX^E@)+VP)h*<6ay3h000O8(j|gj`G;ziGXMYpU;qFBC;$Ke0000000000fC2k0004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>ZFIFySWq43a0Rj{Q6aWAK2msP0f?XK~_gZQI001BX001cf0000000000004jibS?k@c4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b1^SgM=oe(cu-3L0u%!j000080MaFbU7(+}LOK8d0AK(B04M+e00000000000Du7{F8}~`Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}F)vpxXk~a%O928D0~7!N00;omC4ybJkTXRg0000m0000e00000000000001h0i`bh0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyK`v-zcu-3L0u%!j000080MaFbT~t}g0UZDU0KfnM04V?f00000000000Du7uFaQ8{Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}G%rI%E@)+VP)h*<6ay3h000O8(j|gj5O1EaZ2$lOKmq^&DF6Tf0000000000fB|qY004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qG+%6CZe?>cFGNKyXk~a%O928D0~7!N00;omC4yauC318|0001x0000e00000000000001h0VFX10Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyM=oe(cu-3L0u%!j000080MaFbU1Sz%`ZWLm0AK(B04M+e00000000000Du9oF#rH|Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}G%rgoXk~a%O928D0~7!N00;omC4yZrU8P|k0000m0000e00000000000001h0V^^90Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyP%da?cu-3L0u%!j000080MaFbU8D)J<uU*O0AK(B04M+e00000000000Du9IG5`Q}Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}G%ryuXk~a%O928D0~7!N00;omC4yaONal=B0002M0000f00000000000001h0SGey0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyQAI9jWq43a0Rj{Q6aWAK2msP0f?XDjySq&Q0058x001cf0000000000004jio-+Udc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b2KkeM=oe(cu-3L0u%!j000080MaFbUHOM<l`{YU0AK(B04M+e00000000000Du89Gynj0Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2SO2VQyt}G%r>zXk~a%O928D0~7!N00;omC4yZU2KQQO0000W0RR9g00000000000001h0jo3s0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh`Uu<D+WpgwyR!1&qWq43a0Rj{Q6aWAK2msP0f?c4WwL&@o003YB001Ze0000000000004jiTr~gyc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90Usp6=Y+-I?b2KkkE@)+VP)h*<6ay3h000O8(j|gjxR5hNApigXFaQ7mC;$Ke0000000000fC1b!004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFF`J7Wq43a0Rj{Q6aWAK2msP0f?c1K-NYOK006)M001cf0000000000004jiLpA^ac4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SNMJ{M%cu-3L0u%!j000080MaFbT`C;-;eG%B06+o&04V?f00000000000Du9eHUI#2Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)u_#E@)+VP)h*<6ay3h000O8(j|gjh$V7#MgRZ+kN^MxC;$Ke0000000000fB|ba004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFGntDWq43a0Rj{Q6aWAK2msP0f?Z@5Y5Fw)003YB001Ze0000000000004ji_cs6lc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SVE@)+VP)h*<6ay3h000O8(j|gjFkPi#9{>OVFaQ7mC;$Ke0000000000fB|wi004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFHkOMWq43a0Rj{Q6aWAK2msP0f?cEuvgI-W003YB001Ze0000000000004ji*Ej$Gc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SbE@)+VP)h*<6ay3h000O8(j|gj>G-h2S^xk5zyJUMDF6Tf0000000000fB{cA004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFHuD<Xk~a%O928D0~7!N00;omC4yZRjJvx{0001x0000f00000000000001h0q{8h0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvQAaLlWq43a0Rj{Q6aWAK2msP0f?fHCYLznp003YB001Ze0000000000004jiggO8Kc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SgE@)+VP)h*<6ay3h000O8(j|gj83y-SY5)KLAOQdXDF6Tf0000000000fC2qF004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFIGn`Xk~a%O928D0~7!N00;omC4yZ&wqegp0002M0000e00000000000001h0j@g$0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvS1xE}cu-3L0u%!j000080MaFbUAT}lMIitH05AXm04M+e00000000000Du8MJOBW8Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%rCeXk~a%O928D0~7!N00;omC4ya_l-<M}0002M0000f00000000000001h0j4|v0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyLq#rVWq43a0Rj{Q6aWAK2msP0f?X;c_~Cv4002M&001cf0000000000004ji2|WM+c4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b2KkRMJ{M%cu-3L0u%!j000080MaFbU5F)ebVdLG0FVFx04M+e00000000000Du9`Jpcf9Wn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%rUkXk~a%O928D0~7!N00;omC4yaK7HRr50001B0000e00000000000001h0a`u)0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyOD<?-cu-3L0u%!j000080MaFbT`*mxVIKeh05AXm04M+e00000000000DuA2J^%oAWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%rvtXk~a%O928D0~7!N00;omC4ya~39{uf0001B0000e00000000000001h0Xjbb0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyQ7&j@cu-3L0u%!j000080MaFbUFrC+!&(3U0KfnM04V?f00000000000Du9qKL7xBWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%ry_E@)+VP)h*<6ay3h000O8(j|gj7L2>QO#lD@kN^MxDF6Tf0000000000fB{oL004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>cFHuJ>Xk~a%O928D0~7!N00;omC4yb~hia8G0001B0000e00000000000001h0p~yf0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgwyRxW5|cu-3L0u%!j000080MaFbT^R=VT513Q03ZPX04V?f00000000000Du8tK>z@DWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}G%r?1E@)+VP)h*<6ay3h000O8(j|gjJ+@)bO8@`>zyJUMC;$Ke0000000000fB_Lg004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>cFIO&TWq43a0Rj{Q6aWAK2msP0f?YeCdu1yC001xm001Wd0000000000004jiqCx-wc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)u+bXk~a%O928D0~7!N00;omC4yZwP0aih0002M0000e00000000000001h0TM$10Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SNMJ{M%cu-3L0u%!j000080MaFbU9%RTcZUD~06+o&04M+e00000000000Du8(LjVAFWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFGNKyXk~a%O928D0~7!N00;omC4yZ`jr5^F0001x0000d00000000000001h0Xakf0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SRE@)+VP)h*<6ay3h000O8(j|gjPi?SqK>z>%U;qFBCjbBd0000000000fC0Wl004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvOD<?-cu-3L0u%!j000080MaFbT}kC({wV+e05AXm04D$d00000000000Du8RMF0SHWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFHkOMWq43a0Rj{Q6aWAK2msP0f?caQxxPUF003YB001Wd0000000000004jivPA#@c4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vXrXk~a%O928D0~7!N00;omC4ybd{+29d0002M0000e00000000000001h0XRkg0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SbMJ{M%cu-3L0u%!j000080MaFbT}cA-+C~5X0FVFx04M+e00000000000DuAGMgRbIWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFHuJ>Xk~a%O928D0~7!N00;omC4yaWG#3d#0001B0000d00000000000001h0dGeD0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SgE@)+VP)h*<6ay3h000O8(j|gjd}(_GZvX%QAOQdXC;$Ke0000000000fC2PJ004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvR!1&qWq43a0Rj{Q6aWAK2msP0f?Y=+0SZF^003YB001Wd0000000000004jisYn0-c4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vpxXk~a%O928D0~7!N00;omC4yZ$n|oy|0000m0000d00000000000001h0WnDc0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkOE@)+VP)h*<6ay3h000O8(j|gjHBHR?6aWAKzyJUMC;$Ke0000000000fB~UN004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgwyLq#rVWq43a0Rj{Q6aWAK2msP0f?cx~pm&D=002M&001Ze0000000000004ji`$+%*c4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}G%rL&E@)+VP)h*<6ay3h000O8(j|gjOO5oQKmY&$kN^MxCjbBd0000000000fC0!#004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgwyM=oe(cu-3L0u%!j000080MaFbT~BSWaX|n80AK(B04D$d00000000000Du8aO8@|NWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>cFH0_HWq43a0Rj{Q6aWAK2msP0f?Y}FVg4xq001xm001Wd0000000000004ji(@OvVc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}G%rvtXk~a%O928D0~7!N00;omC4yb6Ik~<;0001B0000d00000000000001h0YOXv0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkeE@)+VP)h*<6ay3h000O8(j|gj%>I@vWdHyGzyJUMC;$Ke0000000000fC0x$004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgwyQAI9jWq43a0Rj{Q6aWAK2msP0f?Y`h^V&uL0058x001Ze0000000000004jia!mjLc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}G%ry{E@)+VP)h*<6ay3h000O8(j|gja5NVQKmY&$U;qFBCjbBd0000000000fC2tZ004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgwyRxW5|cu-3L0u%!j000080MaFbU3_VK1aANU03ZPX04M+e00000000000Du95P5=OQWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>cFIGn`Xk~a%O928D0~7!N00;omC4yZ?9{~zO0001B0000d00000000000001h0XR<p0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b2KkkE@)+VP)h*<6ay3h000O8(j|gjJDYoDD*ylhFaQ7mCjbBd0000000000fC0cy004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvK`v-zcu-3L0u%!j000080MaFbT@Y`2Xb1oR0KfnM04M+e00000000000Du87PyhgSWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>ZFGEExXk~a%O928D0~7!N00;omC4yZrHs3Rg0000$0ssIg00000000000001h0e(;b0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b1^SOMJ{M%cu-3L0u%!j000080MaFbT}zGhp+Eot0FVFx04D$d00000000000Du8cQ2+pTWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>ZFGntDWq43a0Rj{Q6aWAK2msP0f?ZE-uyH{E003YB001Wd0000000000004ji)KLHcc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)vFlXk~a%O928D0~7!N00;omC4yZ^<zfCQ0000m0000d00000000000001h0a{W30Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b1^SaE@)+VP)h*<6ay3h000O8(j|gjt2w#8K>z>%U;qFBCjbBd0000000000fC0!-004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvQ7&j@cu-3L0u%!j000080MaFbU1%(nEM@=z0KfnM04M+e00000000000Du8bQvd*VWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>ZFHuD<Xk~a%O928D0~7!N00;omC4yZ^0`uBN0001x0000e00000000000001h0s2z_0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b1^SbM=oe(cu-3L0u%!j000080MaFbU2rrP2|xe<0AK(B04D$d00000000000Du98Q~&^WWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>ZFIFySWq43a0Rj{Q6aWAK2msP0f?a%RdjxL)001BX001Ze0000000000004ji3snFBc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}F)vm}E@)+VP)h*<6ay3h000O8(j|gjoui7cTmS$7zyJUMCjbBd0000000000fC0c&004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgnvS1xE}cu-3L0u%!j000080MaFbT|1k5Wh(#x05AXm04D$d00000000000Du8uRsaBYWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFF`J7Wq43a0Rj{Q6aWAK2msP0f?W`AdT0m$006)M001Ze0000000000004ji(N+Kec4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}G%rI%E@)+VP)h*<6ay3h000O8(j|gjFgD*aivR!sKmq^&C;$Ke0000000000fB_#@004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgwyL`5!WWq43a0Rj{Q6aWAK2msP0f?Z3E^r1ii0058x001Wd0000000000004ji@K*o;c4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}G%rUkXk~a%O928D0~7!N00;omC4yZ~ZLo1c0001B0000d00000000000001h0d-ga0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkYE@)+VP)h*<6ay3h000O8(j|gjN#$YwDF6TfFaQ7mCjbBd0000000000fC2kh004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgwyP%da?cu-3L0u%!j000080MaFbU8^~{zCi#00AK(B04D$d00000000000Du8$SpWcbWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFHtUNWq43a0Rj{Q6aWAK2msP0f?a4Vlq_Zd006)M001Ze0000000000004ji?^yr<c4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}G%ry_E@)+VP)h*<6ay3h000O8(j|gjNdoiQMgRZ+kN^MxC;$Ke0000000000fB~CY004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM6Uu<D+WpgwyQAaLlWq43a0Rj{Q6aWAK2msP0f?aSl7YRTB003YB001Wd0000000000004jiCtCmjc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2$m6VQyt}G%r>zXk~a%O928D0~7!N00;omC4yaiX?p~30000W0RR9f00000000000001h0jyg90Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3UspI^Y+-I?b2KkjM=oe(cu-3L0u%!j000080MaFbU7e$fuUr5C0KfnM04D$d00000000000Du8uTmS%eWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlIA3gGZe?>cFIO&TWq43a0Rj{Q6aWAK2msP0f?a1$&(#12008SC0012T0000000000004ji0$l(AZDDj{Xk}zyZ*XODVQyq!ZDDR{W@U49E^2dcZcs}F1^@s60B8Vc09+yf06k;?0000"
STATUS={'stage':'3F','status':'INCOMPLETE','method':'Matched-operand crossed 2x2x2 gate-level VCD pre-layout power',
        'physical_power_measured':False,'postlayout_power_measured':False,'complete_model_inference':False,
        'peak_frequency_measured':False,'achieved_TOPS_per_W':False,'vcd_annotated':False,'warnings':[],
        'scenarios':[], 'date_utc':datetime.now(timezone.utc).isoformat()}

def sha256(data):return hashlib.sha256(data).hexdigest()

def run(cmd, filename, timeout=600, cwd=None):
 print('COMMAND:', ' '.join(map(str,cmd))[:250],flush=True)
 try:
  p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=timeout,cwd=cwd or WORK)
  s=p.stdout; rc=p.returncode
 except subprocess.TimeoutExpired as e:
  s=e.stdout or b''
  if isinstance(s,bytes):s=s.decode(errors='replace')
  s+='\nTIMEOUT '+str(timeout)+' seconds\n'; rc=124
 (OUT/filename).write_text(s,encoding='utf-8')
 print('Exit code:',rc,'tail:',s[-450:].replace('\n',' | '),flush=True)
 return rc,s

# Source-build fallback from successful Task3C; invoked only if earlier OpenSTA build unavailable.
def ensure_tool():
 cache_tool = Path("/content/Qwen35_OpenSTA_BuildCache/OpenSTA/build/sta" if Path("/content").exists() else str(Path.home()/".cache"/"qwen35_opensta"/"OpenSTA"/"build"/"sta"))
 if cache_tool.is_file() and os.access(cache_tool, os.X_OK):
  print("Reusing working OpenSTA build from Task3C:", cache_tool, flush=True)
  return "sta", str(cache_tool)
 """Use an installed STA; otherwise build official OpenSTA on Ubuntu 24.04.

 Colab's default Ubuntu apt repositories commonly do NOT provide a package
 named `opensta` or `openroad`. We therefore install only documented build
 dependencies using apt and build the official Parallax OpenSTA source.
 """
 for name in ("sta", "opensta", "openroad"):
  path = shutil.which(name)
  if path:
   print("Found STA tool:", path, flush=True)
   return name, path

 if not shutil.which("apt-get"):
  raise RuntimeError("An STA executable was not found. The source-build fallback needs an Ubuntu/Colab runtime with apt-get.")
 prefix = [] if os.geteuid() == 0 else ["sudo"]
 if prefix and not shutil.which("sudo"):
  raise RuntimeError("Building OpenSTA needs permission to install compiler dependencies.")

 # Official OpenSTA Ubuntu 24.04 Dockerfile documents the dependencies and
 # CUDD 3.0.0 dependency: https://github.com/parallaxsw/OpenSTA
 packages = ["git", "ca-certificates", "build-essential", "cmake", "tcl-dev",
             "swig", "bison", "flex", "automake", "autoconf", "libtool",
             "libeigen3-dev", "libfmt-dev", "zlib1g-dev", "pkg-config"]
 rc, _ = run(prefix + ["apt-get", "update", "-qq"], "apt_update_build.log", timeout=480)
 if rc:
  raise RuntimeError("apt update failed; inspect apt_update_build.log")
 rc, _ = run(prefix + ["apt-get", "install", "-y", "-qq"] + packages,
             "apt_install_build_dependencies.log", timeout=720)
 if rc:
  raise RuntimeError("Installing the OpenSTA build dependencies failed; inspect apt_install_build_dependencies.log")

 # Keep the built tool outside the results workspace so a rerun in the same
 # Colab session does not repeat the expensive compilation.
 cache = Path("/content/Qwen35_OpenSTA_BuildCache" if Path("/content").exists()
              else str(Path.home() / ".cache" / "qwen35_opensta"))
 cache.mkdir(parents=True, exist_ok=True)
 sta_exe = cache / "OpenSTA" / "build" / "sta"
 if sta_exe.is_file() and os.access(sta_exe, os.X_OK):
  print("Reusing previously built official OpenSTA:", sta_exe, flush=True)
  return "sta", str(sta_exe)

 # CUDD 3.0.0 has an old generated Makefile that can demand `aclocal-1.14`.
 # Colab provides a newer Automake: regenerate *before* configure/build.
 # Prefer reusing a successful previous build in the current runtime.
 def cudd_built(root):
  return (root / "cudd" / ".libs" / "libcudd.a").is_file()

 git_cudd = cache / "cudd-3.0.0"
 release_cudd = cache / "cudd-release-3.0.0"
 if cudd_built(git_cudd):
  cudd = git_cudd
 elif cudd_built(release_cudd):
  cudd = release_cudd
 else:
  cudd = None
  # If an earlier Task3C run cloned CUDD, repair that exact checkout.
  if git_cudd.exists():
   print("Repairing existing CUDD checkout using the installed Automake.", flush=True)
   rc, _ = run(["autoreconf", "--force", "--install", "--verbose"],
               "cudd_autoreconf_modern.log", timeout=480, cwd=git_cudd)
   if rc == 0:
    rc, _ = run(["bash", "-lc", "./configure"],
                "cudd_configure_modern.log", timeout=300, cwd=git_cudd)
    if rc == 0:
     rc, _ = run(["make", "-j", "2"],
                 "cudd_make_modern.log", timeout=1200, cwd=git_cudd)
     if rc == 0 and cudd_built(git_cudd):
      cudd = git_cudd
   if cudd is None:
    print("Git CUDD repair did not complete; trying the official-release recipe used by OpenSTA.", flush=True)

  if cudd is None:
   # OpenSTA's Dockerfile.ubuntu24.04 uses this CUDD v3.0.0 *release tarball*.
   # Tarball distributions include consistent Autotools build artifacts and
   # avoid the git-checkout file timestamp regeneration trap.
   url = "https://github.com/davidkebo/cudd/releases/download/v3.0.0/cudd-3.0.0.tar.gz"
   archive_path = cache / "cudd-3.0.0-release.tar.gz"
   if not release_cudd.exists():
    if not archive_path.exists():
     try:
      print("Retrieving packaged CUDD 3.0.0 release:", url, flush=True)
      req = urllib.request.Request(url, headers={"User-Agent": "Qwen35-Task3C-OpenSTA/2.0"})
      with urllib.request.urlopen(req, timeout=180) as response:
       data = response.read()
      if len(data) < 100_000:
       raise RuntimeError("The downloaded CUDD archive is unexpectedly small.")
      archive_path.write_bytes(data)
      (OUT / "cudd_release_download.json").write_text(json.dumps({
       "url": url, "bytes": len(data), "sha256": sha256(data)}, indent=2))
     except Exception as e:
      raise RuntimeError("Could not download CUDD release tarball; see cudd_autoreconf_modern.log if present. "
                         "Release download error: " + str(e)) from e
    with tempfile.TemporaryDirectory(prefix="qwen_cudd_extract_", dir=cache) as tmp:
     tdir = Path(tmp).resolve()
     with tarfile.open(archive_path, "r:gz") as tf:
      for item in tf.getmembers():
       target = (tdir / item.name).resolve()
       if not target.is_relative_to(tdir):
        raise RuntimeError("Unsafe path inside downloaded CUDD tarball")
       if item.issym() or item.islnk() or item.isdev():
        raise RuntimeError("Unsupported link/device in CUDD tarball")
      # The archive comes from the source-recipe used by the OpenSTA project.
      tf.extractall(tdir, filter="data")
     roots = [p for p in tdir.iterdir() if p.is_dir() and (p / "configure").is_file()]
     if len(roots) != 1:
      raise RuntimeError("CUDD release archive does not contain one expected source root")
     shutil.move(str(roots[0]), str(release_cudd))
   rc, _ = run(["bash", "-lc", "./configure"],
               "cudd_release_configure.log", timeout=300, cwd=release_cudd)
   if rc:
    raise RuntimeError("CUDD release configure failed; inspect cudd_release_configure.log")
   rc, _ = run(["make", "-j", "2"],
               "cudd_release_make.log", timeout=1200, cwd=release_cudd)
   if rc or not cudd_built(release_cudd):
    raise RuntimeError("CUDD release compilation failed; inspect cudd_release_make.log")
   cudd = release_cudd

 print("CUDD 3.0.0 built successfully:", cudd, flush=True)

 sta_src = cache / "OpenSTA"
 if not sta_src.exists():
  rc, _ = run(["git", "clone", "--depth", "1",
              "https://github.com/parallaxsw/OpenSTA.git", str(sta_src)],
              "clone_opensta.log", timeout=360)
  if rc:
   raise RuntimeError("Could not clone official OpenSTA source; inspect clone_opensta.log")
 build = sta_src / "build"
 build.mkdir(parents=True, exist_ok=True)
 rc, _ = run(["cmake", "-S", str(sta_src), "-B", str(build),
              "-DCMAKE_BUILD_TYPE=Release", "-DCUDD_DIR=" + str(cudd),
              "-DUSE_TCL_READLINE=OFF"],
             "opensta_cmake.log", timeout=400)
 if rc:
  raise RuntimeError("OpenSTA CMake configuration failed; inspect opensta_cmake.log")
 jobs = str(min(4, max(1, os.cpu_count() or 2)))
 rc, _ = run(["cmake", "--build", str(build), "--parallel", jobs],
             "opensta_build.log", timeout=1500)
 if rc or not sta_exe.is_file():
  raise RuntimeError("OpenSTA build did not produce the STA executable; inspect opensta_build.log")
 rc, info = run([str(sta_exe), "-version"], "opensta_version.log", timeout=30)
 # Some versions print their version even when invoked differently; the
 # presence of the compiled binary is the criterion, full STA is checked next.
 print("Official OpenSTA source build ready:", sta_exe, flush=True)
 return "sta", str(sta_exe)



def have_iverilog():
 if shutil.which('iverilog') and shutil.which('vvp'):return
 if not shutil.which('apt-get'):raise RuntimeError('Icarus Verilog missing. Colab/Ubuntu with apt-get is required.')
 p=[] if os.geteuid()==0 else ['sudo']
 if p and not shutil.which('sudo'):raise RuntimeError('Need sudo to install Icarus Verilog')
 rc,_=run(p+['apt-get','update','-qq'],'iverilog_apt_update.log',timeout=600)
 if rc:raise RuntimeError('Cannot update apt for Icarus Verilog')
 rc,_=run(p+['apt-get','install','-y','-qq','iverilog'],'iverilog_apt_install.log',timeout=600)
 if rc:raise RuntimeError('Icarus Verilog apt installation failed')
 if not shutil.which('iverilog') or not shutil.which('vvp'):raise RuntimeError('Icarus Verilog binaries missing after install')

def input_zip():
 candidates=[Path('/content/Qwen35_Task3D_Activity_Power_Results_RECOVERED.zip'),
             Path('/content/Qwen35_Task3D_Activity_Power_Results.zip'),
             Path.cwd()/'Qwen35_Task3D_Activity_Power_Results_RECOVERED.zip']
 for p in candidates:
  if p.is_file():return p
 try:
  from google.colab import files
 except ImportError:
  raise RuntimeError('Place recovered Task3D ZIP in working directory before starting')
 print('Upload Qwen35_Task3D_Activity_Power_Results_RECOVERED.zip (NOT Task3C)',flush=True)
 uploaded=files.upload()
 zips=[Path(n) for n in uploaded if n.lower().endswith('.zip')]
 if len(zips)!=1:raise RuntimeError('Upload exactly one recovered Task3D ZIP')
 return zips[0]

def safe_extract_corpus():
 raw=base64.b85decode(CORPUS_B85.encode())
 if sha256(raw)!=CORPUS_SHA:raise AssertionError('Frozen Task2J corpus has failed checksum')
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  if z.testzip() is not None:raise AssertionError('Corrupt Task2J corpus')
  for n in z.namelist():
   dest=(SIM/n).resolve()
   if not dest.is_relative_to(SIM.resolve()):raise AssertionError('Unsafe corpus path')
   dest.parent.mkdir(parents=True,exist_ok=True)
   dest.write_bytes(z.read(n))
 if not all((SIM/n).is_file() for n in RTL+['tb_task2j_readback.sv']):
  raise AssertionError('Frozen corpus missing RTL or testbench')

def to_signed(value,bits):
 return value-(1<<bits) if value & (1<<(bits-1)) else value

def expected_quant(acc, multiplier, scale, clip_limit):
 p=acc*multiplier
 mag=(abs(p)+32768)>>16
 q=-mag if p<0 else mag
 clipped=int(q < -clip_limit or q > clip_limit)
 q=max(-clip_limit,min(clip_limit,q))
 return q & 255,(q*scale) & 0xFFFFFFFF,clipped

def parse_hex_vector(p):
 return [int(line.strip(),16) for line in p.read_text().splitlines() if line.strip()]

def check_matched_precision_inputs():
 """Independent, strict correctness and matched-operand gates."""
 for stress in ('normal','extreme'):
  for lane in (1,4):
   v4=SIM/'vectors'/f'K8_N4_D8_{stress}_W4_lanes{lane}'
   v8=SIM/'vectors'/f'K8_N4_D8_{stress}_W8_lanes{lane}'
   for name in ('A','Q','K','P','V','G','QG','VG'):
    if (v4/(name+'.hex')).read_bytes() != (v8/(name+'.hex')).read_bytes():
     raise AssertionError('Precision pair has DIFFERENT arithmetic operands: '+stress+' '+str(lane)+' '+name)
   packed=parse_hex_vector(v4/'W.hex')
   unfolded=[]
   for item in packed:
    unfolded += [to_signed(item & 15,4)&255,to_signed((item>>4)&15,4)&255]
   if len(packed)!=32 or len(unfolded)!=64 or unfolded!=parse_hex_vector(v8/'W.hex'):
    raise AssertionError('Signed W8 weights are NOT exact unpacked W4 weights')
   for bits,folder in ((4,v4),(8,v8)):
    acc=[]
    for suffix in ('G','QG','VG'):
     acc.extend(to_signed(v,32) for v in parse_hex_vector(folder/(suffix+'.hex')))
    if len(acc)!=64:raise AssertionError('Expected exactly 64 accumulator references')
    oracle=[]
    for idx,value in enumerate(acc):
     mul=(4096 if bits==4 else 1024) if idx<16 else (1024 if idx<32 else 2048)
     scale=32 if idx<16 else (64 if idx<32 else 128)
     ceiling=(7 if bits==4 else 127) if idx<16 else 127
     oracle.append(expected_quant(value,mul,scale,ceiling))
    qe=parse_hex_vector(folder/'QE.hex');de=parse_hex_vector(folder/'DE.hex');ce=parse_hex_vector(folder/'CE.hex')
    if len(qe)!=64 or len(de)!=64 or len(ce)!=64 or oracle!=list(zip(qe,de,ce)):
     raise AssertionError('Independent fixed-point quantization oracle FAILED '+str(folder))
  for bits in (4,8):
   x=SIM/'vectors'/f'K8_N4_D8_{stress}_W{bits}_lanes1'
   y=SIM/'vectors'/f'K8_N4_D8_{stress}_W{bits}_lanes4'
   for name in ('A','W','G','Q','K','P','V','QG','VG','QE','DE','CE'):
    if (x/(name+'.hex')).read_bytes() != (y/(name+'.hex')).read_bytes():
     raise AssertionError('Different operands across PE lane comparison: '+stress+' '+str(bits)+' '+name)
 STATUS['matched_operand_checks_passed']=True
 STATUS['weight_format_method']='Unpacked sign-extension: same numeric GEMV weights for W4 and W8, different byte traffic / requant policy'
 print('Matched operands and independent quantization oracle: 8/8 PASS',flush=True)

def inspect_3d_archive(path):
 with zipfile.ZipFile(path) as z:
  if z.testzip() is not None:raise AssertionError('Corrupt Task3D results ZIP')
  necessary=['input/NangateOpenCellLibrary_typical.lib','input/task3a_lane1_top_mapped.v','input/task3a_lane4_top_mapped.v','results/status.json','results/Task3D_constraints.sdc']
  if not set(necessary).issubset(z.namelist()):raise RuntimeError('This is not a recovered Task3D archive; wrong ZIP uploaded')
  sta=json.loads(z.read('results/status.json'))
  if sta['status']!='PASS_ASSUMPTION_BASED_POWER_SCENARIOS':raise RuntimeError('Task3D source status not PASS')
  dests={}
  for n in necessary:
   p=ROOT/Path(n).name;p.write_bytes(z.read(n));dests[n]=p
  for n,sha in [('input/NangateOpenCellLibrary_typical.lib',EXPECTED_LIB)]+[
   (f'input/{top}_mapped.v',EXPECT) for top,EXPECT in EXPECTED_NET.items()]:
   if sha256(dests[n].read_bytes())!=sha:raise AssertionError('Task3D source checksum mismatch: '+n)
  STATUS['source_archive_sha256']=sha256(path.read_bytes())
  STATUS['frozen_netlist_hashes']=EXPECTED_NET
 return dests

def balanced_span(data,start):
 op=data.find('{',start)
 if op<0:raise ValueError('Missing Liberty opening brace')
 d=0
 for j in range(op,len(data)):
  if data[j]=='{':d+=1
  elif data[j]=='}':
   d-=1
   if d==0:return data[op+1:j]
 raise ValueError('Unclosed Liberty braces')

def cell_function(lib,cell,output):
 m=re.search(r'(?m)^\s*cell\s*\(\s*'+re.escape(cell)+r'\s*\)\s*\{',lib)
 if not m:raise AssertionError('Missing cell in frozen Liberty: '+cell)
 body=balanced_span(lib,m.start())
 p=re.search(r'\bpin\s*\(\s*'+re.escape(output)+r'\s*\)\s*\{',body)
 if not p:raise AssertionError('Missing output pin '+output+' for '+cell)
 pin=balanced_span(body,p.start())
 fm=re.search(r'\bfunction\s*:\s*"([^"]+)"',pin)
 if not fm:raise AssertionError('Missing Boolean function '+cell)
 return fm.group(1).strip()

def make_cell_models(lib):
 # Synthesize zero-delay functional models directly from frozen Liberty Boolean functions.
 # Never claim these models include SDF cell delays, PVT variation or glitch power.
 lines=['`timescale 1ns/1ps','// Zero-delay Nangate functional models generated from frozen Liberty.']
 stats={}
 for cell in ['AND2_X1','AND3_X1','AND4_X1','AOI21_X1','AOI211_X1','AOI221_X1','AOI222_X1','AOI22_X1',
              'DFFR_X1','DFF_X1','INV_X1','MUX2_X1','NAND2_X1','NAND3_X1','NAND4_X1',
              'NOR2_X1','NOR3_X1','NOR4_X1','OAI211_X1','OAI21_X1','OAI221_X1','OAI222_X1','OAI22_X1','OAI33_X1',
              'OR2_X1','OR3_X1','OR4_X1','XNOR2_X1','XOR2_X1']:
  if cell=='DFF_X1':
   lines.append('module DFF_X1(input CK,input D,output reg Q,output QN);assign QN=~Q;always @(posedge CK) Q<=D;endmodule')
   stats[cell]='posedge DFF with inverted QN';continue
  if cell=='DFFR_X1':
   lines.append('module DFFR_X1(input CK,input RN,input D,output reg Q,output QN);assign QN=~Q;always @(posedge CK or negedge RN) if(!RN)Q<=1\'b0;else Q<=D;endmodule')
   stats[cell]='posedge DFF with asynchronous active-low reset RN';continue
  out='Z' if cell in ('MUX2_X1','XOR2_X1') else 'ZN'
  expr=cell_function(lib,cell,out)
  if not re.fullmatch(r'[A-Za-z0-9_ !&|^()]+',expr):raise AssertionError('Unsupported Liberty expression: '+cell+' '+expr)
  inputs=sorted(set(re.findall(r'\b[A-Z][A-Z0-9]*\b',expr)))
  assert all(s in ['A','B','S','A1','A2','A3','A4','B1','B2','B3','C1','C2'] for s in inputs),(cell,expr)
  lines.append('module '+cell+'('+','.join('input '+s for s in inputs)+',output '+out+'); assign '+out+' = '+expr+'; endmodule')
  stats[cell]=expr
 text='\n'.join(lines)+'\n'
 f=SIM/'Nangate45_ZeroDelay_Models.v';f.write_text(text)
 (OUT/'cell_model_manifest.json').write_text(json.dumps(stats,indent=2))
 return f

def generate_tb(lane):
 template=(SIM/'tb_task2j_readback.sv').read_text()
 old='localparam integer K_MAX=16,N_OUT=8,N_INPUTS=2,MAX_SEQ=8,MAX_DIM=16;'
 if template.count(old)!=1:raise AssertionError('Unexpected frozen testbench dimension declaration')
 template=template.replace(old,'localparam integer K_MAX=8,N_OUT=8,N_INPUTS=2,MAX_SEQ=4,MAX_DIM=8;')
 template=template.replace('parameter integer PE_COUNT=4;',f'parameter integer PE_COUNT={lane};')
 expr=r'qwen35_shared_io_top #\(\.K_MAX\(K_MAX\),\.N_OUT\(N_OUT\),\.N_INPUTS\(N_INPUTS\),\s*\.MAX_SEQ\(MAX_SEQ\),\.MAX_DIM\(MAX_DIM\),\.LANES\(PE_COUNT\)\) dut \(\.\*\);'
 template,num=re.subn(expr,f'task3a_lane{lane}_top dut (.*);',template)
 if num!=1:raise AssertionError('Could not bind frozen testbench to Task3A wrapper')
 if 'outputs=0;' not in template:raise AssertionError('Could not instrument frozen testbench')
 template=template.replace('    @(negedge clk);bus_valid=0;end_cycle=cycle_ctr;',
                           '    @(negedge clk);bus_valid=0;end_cycle=cycle_ctr;\n'
                           '    if ($test$plusargs(\"VCD_CAPTURE\")) $dumpoff;',1)
 template=template.replace('    outputs=0;', """    outputs=0;
    begin : waveform_setup
      reg [8*512-1:0] vcd_file;
      if ($value$plusargs("VCD=%s",vcd_file)) begin
        $dumpfile(vcd_file);
        $dumpvars(1,dut);
      end
    end""",1)
 out=SIM/f'tb_task3f_lane{lane}.sv';out.write_text(template)
 return out

def case_cmd(case,readmode,vcd=None):
 m=re.fullmatch(r'K(\d+)_N(\d+)_D(\d+)_(normal|extreme)_W([48])_lanes([14])',case)
 if not m:raise ValueError('Bad test case name '+case)
 K,N,D,stress,W,L=m.groups();K=int(K);N=int(N);D=int(D);W=int(W)
 cmd=[f'+L={K}',f'+N={N}',f'+D={D}',f'+MODE4={int(W==4)}',f'+QLEN={16+N*N+N*D}',f'+READMODE={readmode}']
 plus={'A_FILE':'A','W_FILE':'W','G_FILE':'G','Q_FILE':'Q','K_FILE':'K','P_FILE':'P','V_FILE':'V',
       'QG_FILE':'QG','VG_FILE':'VG','QUANT_FILE':'QE','DEQUANT_FILE':'DE','CLIP_FILE':'CE'}
 for key,name in plus.items():cmd.append(f'+{key}=vectors/{case}/{name}.hex')
 if vcd is not None:cmd.extend(['+VCD='+str(vcd.resolve()),'+VCD_CAPTURE'])
 return cmd

def run_simulations(model_path):
 rows=[]
 for lane in (1,4):
  top=f'task3a_lane{lane}_top';tb=generate_tb(lane)
  wrapper=SIM/f'{top}.v'
  # RTL baseline wrapper mirrors exactly the parameters of Task3A.
  wrap="""module TOP (
input clk,rst_n,cmd_valid,input [1:0] cmd_op,input [11:0] k_length,input weight_is_int4,
input [7:0] seq_len,head_dim,input [15:0] requant_multiplier_q16,dequant_scale_q8,
input bus_valid,bus_write,input [3:0] bus_target,input [15:0] bus_addr,input [7:0] bus_wdata,
output bus_ready,bus_error,bus_rvalid,output [31:0] bus_rdata,output busy,done,cmd_error,
output [1:0] last_op, output [31:0] active_cycles,mac_count,accepted_writes,accepted_reads);
qwen35_shared_io_top #(.K_MAX(8),.N_OUT(8),.N_INPUTS(2),.MAX_SEQ(4),.MAX_DIM(8),.LANES(LANE)) core (.*);
endmodule""".replace('TOP',top).replace('LANES(LANE)',f'LANES({lane})')
  wrapper.write_text(wrap+'\n')
  mapped=ROOT/f'{top}_mapped.v'
  sources=[str(SIM/f) for f in RTL]
  jobs={
   'rtl':['iverilog','-g2012','-s','tb_task2i_shared_bus','-o',str(SIM/f'rtl_lane{lane}.vvp'),str(tb),str(wrapper)]+sources,
   'gates':['iverilog','-g2012','-s','tb_task2i_shared_bus','-o',str(SIM/f'gate_lane{lane}.vvp'),str(tb),str(mapped),str(model_path)]}
  for typ,command in jobs.items():
   rc,log=run(command,f'compile_{typ}_lane{lane}.log',timeout=600,cwd=SIM)
   if rc:raise RuntimeError(f'{typ} compile lane{lane} failed, see its compilation log')
   if re.search(r'Unknown module type|unresolved|error:',log,re.I):raise RuntimeError(f'{typ} compiler unresolved cell')
  for case in [x for x in CASE_LIST if x.endswith(f'_lanes{lane}')]:
   base=case.rsplit('_lanes',1)[0]
   for typ in ('rtl','gates'):
    vcd=OUT/f'{case}_mapped.vcd' if typ=='gates' else None
    command=['vvp',str(SIM/f'{"gate" if typ=="gates" else "rtl"}_lane{lane}.vvp')]+case_cmd(case,2,vcd)
    rc,log=run(command,f'{case}_{typ}.log',timeout=900,cwd=SIM)
    if rc or 'PASS READBACK POLICY' not in log:raise RuntimeError(f'{typ} verification FAILED for {case} (see log)')
    mat=re.search(r'TIMING_BUS_TOTAL cycles=(\d+) accepted_writes=(\d+) accepted_reads=(\d+) outputs=(\d+) read_mode=(\d+)',log)
    if not mat:raise RuntimeError('TB did not produce transfer counters')
    cyc,wr,rd,outs,mode=map(int,mat.groups())
    if rd!=outs or mode!=2 or outs!=64:raise RuntimeError('Incorrect matched quantized-only transfer count')
    expected_cycles={(1,4):683,(4,4):347,(1,8):715,(4,8):379}[(lane,int(case.rsplit('_W',1)[1][0]))]
    if cyc!=expected_cycles:raise RuntimeError(f'Unexpected bus cycle count for {case}: {cyc} vs {expected_cycles}')
    if typ=='gates':
     if not vcd.is_file() or vcd.stat().st_size<10000:raise RuntimeError('Missing mapped-gate VCD '+str(vcd))
    rows.append(dict(case=case,lanes=lane,implementation=typ,cycles=cyc,writes=wr,reads=rd,
                     outputs=outs,VCD_bytes=vcd.stat().st_size if vcd else 0,status='PASS'))
 for case in CASE_LIST:
  rr=[x for x in rows if x['case']==case]
  if len(rr)!=2 or {r['implementation'] for r in rr}!={'rtl','gates'}:
   raise RuntimeError('Missing RTL/gate simulation result for '+case)
  if rr[0]['cycles']!=rr[1]['cycles']:
   raise RuntimeError('RTL vs mapped gates TRUE cycle mismatch for '+case)
 if len(rows)!=2*len(CASE_LIST):
  raise RuntimeError('Unexpected incomplete Task3F simulation coverage')
 return rows

def make_sta_tcl(top,case,vcd):
 tcl=OUT/(case+'_sta.tcl')
 # Time constraints carried over from Task3D, no physical wire parasitic.
 lines=[
 f'read_liberty {{{(ROOT/"NangateOpenCellLibrary_typical.lib").resolve()}}}',
 f'read_verilog {{{(ROOT/(top+"_mapped.v")).resolve()}}}',
 f'link_design -no_black_boxes {top}',
 f'read_sdc {{{(ROOT/"Task3D_constraints.sdc").resolve()}}}',
 f'puts "TASK3F_ACTIVITY_BEGIN {case}"',
 f'read_vcd -scope tb_task2i_shared_bus/dut {{{vcd.resolve()}}}',
 'report_activity_annotation',
 'puts "TASK3F_PORT_VCD_ACTIVITY [get_property [get_ports bus_valid] activity]"',
 f'puts "TASK3F_POWER_BEGIN {case}"',
 'report_power -digits 9',
 f'puts "TASK3F_POWER_END {case}"',
 ]
 tcl.write_text('if {[catch {\n'+''.join('  '+s+'\n' for s in lines)+'} err opts]} {\n puts stderr "TASK3F_FATAL: $err"\n exit 2\n}\n')
 return tcl

def parse_sta_power(text,case):
 a=text.find('TASK3F_POWER_BEGIN '+case);b=text.find('TASK3F_POWER_END '+case)
 ma=re.search(r'(?m)^TASK3F_PORT_VCD_ACTIVITY\s+(.+)$',text)
 if not ma or 'vcd' not in ma.group(1).lower():
  raise RuntimeError('OpenSTA did not confirm VCD annotation of bus_valid port: '+case)
 ar=re.search(r'(?m)^\s*vcd\s+(\d+)\s*$',text)
 ur=re.search(r'(?m)^\s*unannotated\s+(\d+)\s*$',text)
 if not ar or not ur or int(ar.group(1))<=0 or int(ur.group(1))!=0:
  raise RuntimeError('VCD annotation missing/incomplete: '+case)
 if a<0 or b<=a:raise RuntimeError('Missing report_power section: '+case)
 section=text[a:b]
 m=re.search(r'(?m)^\s*Total\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)',section)
 if not m:raise RuntimeError('Malformed power table: '+case)
 internal,switch,leak,total=[float(v) for v in m.groups()]
 if abs(internal+switch+leak-total)>max(1e-8,abs(total)*1e-3):raise AssertionError('Power table subtotal mismatch')
 warns=re.findall(r'(?m)^(?:Warning|Error)\s+\d+:.*$',text)
 return {'total_mW':total*1000,'internal_mW':internal*1000,'switching_mW':switch*1000,'leakage_mW':leak*1000,
         'warnings':warns,'annotated_pins':int(ar.group(1)),'unannotated_pins':int(ur.group(1)),
         'nonconverged':any('did not converge' in w.lower() for w in warns)}

def save_csv(file,rows):
 if not rows:return
 with (OUT/file).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def package_and_download():
 dest=(WORK.parent/NAME).resolve()
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for folder in (OUT,):
   for file in sorted(folder.rglob('*')):
    if file.is_file():z.write(file,file.relative_to(WORK).as_posix())
  # Include hashes and metadata, not 6.7 MB Liberty or >4 MB netlists again.
 with zipfile.ZipFile(dest) as z:
  if z.testzip() is not None:raise RuntimeError('Failed output ZIP validation')
 print('Task3F results ZIP:',dest,'bytes',dest.stat().st_size,flush=True)
 try:
  from google.colab import files
  files.download(str(dest))
 except ImportError:pass
 return dest

def main():
 # Discard stale partial Task3F reports. Previous global OpenSTA build cache is retained.
 if OUT.exists():shutil.rmtree(OUT)
 for folder in [WORK,OUT,ROOT,SIM]:folder.mkdir(parents=True,exist_ok=True)
 try:
  path=input_zip()
  inspect_3d_archive(path)
  safe_extract_corpus()
  check_matched_precision_inputs()
  have_iverilog()
  lib=(ROOT/'NangateOpenCellLibrary_typical.lib').read_text(encoding='utf-8')
  model=make_cell_models(lib)
  rows=run_simulations(model)
  save_csv('matched_rtl_gate_cases.csv',rows)
  print('Task3F RTL/mapped-gate comparisons: 8/8 workloads, 16/16 simulations PASS',flush=True)
  sta_type,sta_exe=ensure_tool()
  STATUS['sta_executable']=sta_exe
  pows=[]
  for case in CASE_LIST:
   lane=int(case.rsplit('_lanes',1)[1]);top=f'task3a_lane{lane}_top'
   vcd=OUT/f'{case}_mapped.vcd'
   tcl=make_sta_tcl(top,case,vcd)
   cmd=[sta_exe,'-exit',str(tcl)] if sta_type=='sta' else [sta_exe,'-exit',str(tcl)]
   rc,log=run(cmd,case+'_sta.log',timeout=600,cwd=WORK)
   if rc or 'TASK3F_POWER_END '+case not in log:raise RuntimeError('OpenSTA report missing or errored '+case)
   r=parse_sta_power(log,case)
   record={'case':case,'lanes':lane,'top':top,'vcd_bytes':vcd.stat().st_size,**r}
   STATUS['scenarios'].append(record)
   pows.append({k:record[k] for k in ('case','lanes','top','vcd_bytes','total_mW','internal_mW','switching_mW','leakage_mW','annotated_pins','unannotated_pins','nonconverged')})
   print('VCD-ANNOTATED POWER',case,round(r['total_mW'],5),'mW; convergence warning',r['nonconverged'],flush=True)
  save_csv('gate_vcd_power_cases.csv',pows)
  # Full crossed 2 precision x 2 stress x 2 lanes analysis.
  # The same K/N/D arithmetic data and numerical weights are used for each
  # W4 vs W8 pair, except for storage packing and output requant policy.
  reference={r['case']:r for r in rows if r['implementation']=='gates'}
  results=[]
  for rec in pows:
   case=rec['case']
   m=re.fullmatch(r'K8_N4_D8_(normal|extreme)_W(4|8)_lanes(1|4)',case)
   if not m:raise AssertionError('Unrecognized factorial case')
   stress,bits,lanes=m.groups();bits=int(bits);lanes=int(lanes)
   raw=reference[case];cyc=int(raw['cycles']);power=float(rec['total_mW'])
   # P[mW] * cycles / f[MHz] = nJ. This is a rough energy estimate using
   # average gate-level VCD power and ideal 100 MHz; not physically metered.
   results.append({'case':case,'stress':stress,'weight_bits':bits,'lanes':lanes,
                   'reads':raw['reads'],'writes':raw['writes'],'verified_outputs':raw['outputs'],
                   'cycles':cyc,'frequency_assumed_MHz':100,'latency_us_at_100MHz':cyc/100,
                   'vcd_annotated_power_mW':power,'estimated_energy_nJ':power*cyc/100,
                   'estimated_energy_per_output_pJ':power*cyc/100*1000/64,
                   'vcd_annotated_pins':rec['annotated_pins'],
                   'activity_convergence_warning':rec['nonconverged']})
  results.sort(key=lambda t:(t['stress'],t['weight_bits'],t['lanes']))
  if len(results)!=8:raise AssertionError('Not all eight fully crossed conditions were run')
  save_csv('matched_factorial_energy_cases.csv',results)
  idx={(r['stress'],r['weight_bits'],r['lanes']):r for r in results}
  pairs=[]
  for stress in ('normal','extreme'):
   for bits in (4,8):
    one=idx[stress,bits,1];four=idx[stress,bits,4]
    pairs.append({'comparison':'one_vs_four_lanes','stress':stress,'bits':bits,
                  'one_lane_cycles':one['cycles'],'four_lane_cycles':four['cycles'],
                  'speedup_x':one['cycles']/four['cycles'],
                  'one_lane_energy_nJ':one['estimated_energy_nJ'],
                  'four_lane_energy_nJ':four['estimated_energy_nJ'],
                  'energy_saving_percent':100*(1-four['estimated_energy_nJ']/one['estimated_energy_nJ']),
                  'notes':'Matched signed inputs, pre-layout zero-delay VCD; 100 MHz ideal clock assumption'})
  save_csv('lane_comparisons.csv',pairs)
  pp=[]
  for stress in ('normal','extreme'):
   for lane in (1,4):
    w4=idx[stress,4,lane];w8=idx[stress,8,lane]
    pp.append({'stress':stress,'lanes':lane,'W4_cycles':w4['cycles'],'W8_cycles':w8['cycles'],
               'W4_writes':w4['writes'],'W8_writes':w8['writes'],
               'W4_power_mW':w4['vcd_annotated_power_mW'],
               'W8_power_mW':w8['vcd_annotated_power_mW'],
               'W4_energy_nJ':w4['estimated_energy_nJ'],
               'W8_energy_nJ':w8['estimated_energy_nJ'],
               'W8_minus_W4_energy_percent':100*(w8['estimated_energy_nJ']/w4['estimated_energy_nJ']-1),
               'notes':'Same signed numerical weights; W8 unpacks signed W4 nibbles, GEMV requant gains differ'})
  save_csv('precision_paired_comparisons.csv',pp)
  STATUS['factorial_rows']=len(results)
  STATUS['lane_pair_comparisons']=len(pairs)
  STATUS['matched_precision_comparisons']=len(pp)
  STATUS['vcd_annotated']=True
  STATUS['simulations_passed']=len(rows)
  STATUS['independent_workloads']=len(CASE_LIST)
  STATUS['rtl_gates_simulations_per_workload']=2
  STATUS['power_reports_completed']=len(pows)
  STATUS['power_reports_error_free']=all(not r['nonconverged'] for r in pows)
  STATUS['estimated_frequency_MHz']=100
  STATUS['strict_matched_operand_factorial']=True
  STATUS['all_scenario_reports_converged']=all(not r['nonconverged'] for r in pows)
  STATUS['status']='PASS_GATE_VCD_POWER_WITH_WARNINGS' if not STATUS['all_scenario_reports_converged'] else 'PASS_GATE_VCD_POWER_PRELAYOUT'
  (OUT/'LIMITATIONS.txt').write_text(
   "Task 3F full-crossed matrix is 2x2x2: weight storage format W4/W8, "
   "input stress normal/extreme, and 1/4 arithmetic lanes, for fixed K8 N4 D8.\n"
   "W8 cases use exact sign-extension of packed W4 signed 4-bit GEMV weights. "
   "A/Q/K/P/V and raw output references match byte-for-byte at a fixed stress level. "
   "This isolates format/transfer/quant-output-policy effects with matched numeric operands, "
   "NOT the accuracy/dynamic-range benefit of unconstrained 8-bit values.\n"
   "No full-model Qwen inference, analog measurement, SRAM macro, chip placement, "
   "wire parasitics, clock tree, SDF cell delays, or physical signoff.\n"
   "OpenSTA reports mapped-Nangate45 Liberty power using gate-level VCD; ideal 100 MHz "
   "clock with previously constrained pre-layout timing, quantized-only readback.\n"
   "Energy nJ = reported VCD-average mW times verified bus cycles / 100 MHz; "
   "VCD includes simulation startup/reset. This is a workload proxy, not a fully "
   "metered energy value. No achieved ASIC TOPS/W.\n"
   "Only two fixed deterministic stress cases, no statistical generalization.\n"
  )
 except Exception:
  STATUS['status']='INCOMPLETE';(OUT/'ERROR.txt').write_text(traceback.format_exc())
  print('Task3F FAILURE:',traceback.format_exc()[-2000:],flush=True)
 finally:
  (OUT/'status.json').write_text(json.dumps(STATUS,indent=2))
  package_and_download()
 if STATUS['status']=='INCOMPLETE':raise RuntimeError('Task3F did not complete; upload results ZIP for diagnosis')

if __name__=='__main__':main()
