function run_SAILNet_v3()
% =========================================================================
% SAIL-Net v3 : methode modifiee (alignement des rayons sur l'orientation)
%
% Methode proposee
%   1) Alignement : les 8 rayons sont remis dans l'ordre du batiment a l'aide
%      de l'orientation (yaw) de l'agent. Le yaw n'est pas une entree du reseau.
%   2) Trois branches FC + projection + LayerNorm
%   3) Bloc SE (attention par canal)      4) Tete de regression
%   L'auto-attention a un seul jeton est retiree (sans effet dans l'ablation R1).
%
% Experiences (reglages fixes a l'avance, identiques pour tous les reseaux)
%   A. Comparaison avec les references, SANS et AVEC alignement
%   B. Modalites (semantique / distance / fusion)
%   C. Ablation (SE, attention, branches, FCN de meme taille)
%   D. Validation par blocs spatiaux (cellules de 1 m)
%   E. Robustesse : bruit sur les distances, etiquettes fausses ou manquantes,
%      orientation fausse
%   F. Nombre de parametres et temps d'inference
%
% Utilisation : placer dans le meme dossier que les deux fichiers .csv, puis
%   run_SAILNet_v3
% Le calcul est long (plusieurs heures sur CPU). Il peut etre interrompu et
% relance : les modeles deja calcules sont relus dans results_v3/parts.
% Si vous changez un reglage, supprimez d'abord le dossier results_v3.
%
% Requis : Deep Learning Toolbox, Statistics and Machine Learning Toolbox
% =========================================================================
close all; clc;

%% ------------------------- Configuration --------------------------------
cfg.seed      = 42;
cfg.K         = 5;
cfg.dMax      = 10;
cfg.Db        = 128;           % largeur de chaque branche
cfg.Dw        = 403;           % FCN apparie : 124 597 parametres (propose : 124 562)
cfg.D         = 128;           % dimension latente
cfg.heads     = 4;             % variante avec attention seulement
cfg.r         = 8;             % reduction du bloc SE
cfg.headWidth = 256;
cfg.dropout   = 0.3;
cfg.epochs    = 200;
cfg.batch     = 64;
cfg.lr        = 1e-3;          % multiplie par 0,3 toutes les 50 epoques
cfg.lrDrop    = 0.3;
cfg.lrPeriod  = 50;
cfg.trees     = 200;
cfg.knn       = 5;
cfg.env       = 'cpu';
cfg.cell      = 1;             % taille des cellules pour la validation par blocs (m)
cfg.snr       = 0:5:30;        % dB
cfg.pLab      = [0.05 0.10 0.20 0.30];  % part d'etiquettes fausses / manquantes
cfg.pYaw      = [0.05 0.10 0.20];       % part d'echantillons mal orientes
cfg.rep       = 10;            % tirages par pli et par niveau

here    = fileparts(mfilename('fullpath'));
outDir  = fullfile(here,'results_v3');
partDir = fullfile(outDir,'parts');
if ~exist(partDir,'dir'), mkdir(partDir); end

%% ------------------------- Donnees --------------------------------------
data = loadDataset(fullfile(here,'semantic_localization_dataset.csv'), ...
                   fullfile(here,'semantic_localization_dataset_meta.csv'), cfg);
N     = size(data.Y,1);
folds = [makeFolds(data,cfg), makeBlockFolds(data,cfg)];   % 1 : aleatoire, 2 : blocs
pname = {'random','block'};

%% ------------------------- Modeles --------------------------------------
% nom, type, entrees ('all','sem','dist'), alignement, blocs, robustesse
M = { 'SAIL-Net (proposed)',             'PROP',     'all', 1,1,1
      'LSBoost',                         'GB',       'all', 1,1,1
      'Random Forest',                   'RF',       'all', 1,1,1
      'kNN',                             'KNN',      'all', 1,1,1
      'CNN',                             'CNN',      'all', 1,1,1
      'LSTM',                            'LSTM',     'all', 1,1,1
      'SAIL-Net without alignment',      'PROP',     'all', 0,1,1
      'LSBoost without alignment',       'GB',       'all', 0,1,0
      'Random Forest without alignment', 'RF',       'all', 0,1,0
      'kNN without alignment',           'KNN',      'all', 0,1,0
      'CNN without alignment',           'CNN',      'all', 0,1,0
      'LSTM without alignment',          'LSTM',     'all', 0,1,0
      'Semantic-only',                   'PROP',     'sem', 1,0,0
      'Distance-only',                   'PROP',     'dist',1,0,0
      'Without SE',                      'FCN3',     'all', 1,0,0
      'With self-attention',             'PROP_ATT', 'all', 1,0,0
      'Single branch + SE',              'SINGLE_SE','all', 1,0,0
      'FCN (parameter-matched)',         'FCN_WIDE', 'all', 1,1,0 };
nM   = size(M,1);
cols = struct('all',1:96,'sem',data.iSem,'dist',data.iDist);
lev  = robustLevels(cfg);                 % liste des perturbations

pred = nan(N,2,nM,2);
rob  = nan(numel(lev),nM);                % RMSE sous perturbation
sse  = zeros(numel(lev),nM);  cnt = zeros(numel(lev),nM);
npar = nan(1,nM);  tinf = nan(1,nM);

%% ------------------------- Apprentissage --------------------------------
t0 = tic;
for p = 1:2
    for k = 1:cfg.K
        te = find(folds(:,p)==k);  tr = find(folds(:,p)~=k);
        for m = 1:nM
            if p==2 && ~M{m,5}, continue; end
            c    = cols.(M{m,3});
            file = fullfile(partDir,sprintf('%s_f%d_m%02d.mat',pname{p},k,m));
            if exist(file,'file')
                S = load(file);  S = S.S;
            else
                rng(cfg.seed + 100*k + m + 5000*(p-1));
                Xtr = prepare(data.X(tr,:),data.yaw(tr),M{m,4});
                net = trainModel(M{m,2},Xtr(:,c),data.Y(tr,:),cfg);
                S   = struct('P',[],'sse',zeros(numel(lev),1),'cnt',zeros(numel(lev),1), ...
                             'npar',NaN,'tinf',NaN);
                Xte = prepare(data.X(te,:),data.yaw(te),M{m,4});
                S.P = predictModel(net,Xte(:,c));
                if isfield(net,'net'), S.npar = countParams(net.net); end
                if p==1 && k==1, S.tinf = inferenceTime(net,Xte(1,c)); end
                if p==1 && M{m,6}, [S.sse,S.cnt] = robustness(net,data,te,M{m,4},c,lev,cfg,k); end
                save(file,'S');
            end
            pred(te,:,m,p) = S.P;
            npar(m) = S.npar;
            if p==1
                sse(:,m) = sse(:,m)+S.sse;  cnt(:,m) = cnt(:,m)+S.cnt;
                if k==1, tinf(m) = S.tinf; end
            end
            e = errDist(S.P,data.Y(te,:));
            fprintf('%-6s pli %d/%d  %-34s RMSE = %.3f m   (%.1f min)\n', ...
                    pname{p},k,cfg.K,M{m,1},sqrt(mean(e.^2)),toc(t0)/60);
        end
    end
end
ok = cnt>0;  rob(ok) = sqrt(sse(ok)./cnt(ok));

%% ------------------------- Metriques et sorties -------------------------
R  = struct('name',{},'protocol',{},'npar',{},'tinf',{},'err',{},'rmse',{},'sd',{}, ...
            'mae',{},'a05',{},'a10',{},'foldRmse',{});
fc = fopen(fullfile(outDir,'metrics.csv'),'w');
fs = fopen(fullfile(outDir,'resume.txt'),'w');
fprintf(fc,'Protocol,Model,Parameters,Inference (ms),RMSE (m),Std (m),MAE (m),Acc0.5 (%%),Acc1.0 (%%)');
fprintf(fc,',Fold %d',1:cfg.K);  fprintf(fc,'\n');
for p = 1:2
    for out = [1 fs], fprintf(out,'\n===== Protocole : %s =====\n',pname{p}); end
    for m = 1:nM
        if p==2 && ~M{m,5}, continue; end
        e = errDist(pred(:,:,m,p),data.Y);
        f = zeros(1,cfg.K);
        for k = 1:cfg.K, f(k) = sqrt(mean(e(folds(:,p)==k).^2)); end
        r = struct('name',M{m,1},'protocol',pname{p},'npar',npar(m),'tinf',tinf(m),'err',e, ...
                   'rmse',sqrt(mean(e.^2)),'sd',std(f),'mae',mean(e), ...
                   'a05',100*mean(e<=0.5),'a10',100*mean(e<=1),'foldRmse',f);
        R(end+1) = r; %#ok<AGROW>
        fprintf(fc,'%s,%s,%g,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f',r.protocol,r.name,r.npar,r.tinf, ...
                r.rmse,r.sd,r.mae,r.a05,r.a10);
        fprintf(fc,',%.3f',f);  fprintf(fc,'\n');
        for out = [1 fs]
            fprintf(out,'%-34s RMSE %.3f +/- %.3f  MAE %.3f  Acc0.5 %.2f  Acc1.0 %.2f | plis%s\n', ...
                    r.name,r.rmse,r.sd,r.mae,r.a05,r.a10,sprintf(' %.3f',f));
        end
    end
end
fclose(fc);
iR = find([M{:,6}]);
fr = fopen(fullfile(outDir,'robustness.csv'),'w');
fprintf(fr,'Test,Level');  fprintf(fr,',%s',M{iR,1});  fprintf(fr,'\n');
for i = 1:numel(lev)
    fprintf(fr,'%s,%g',lev(i).test,lev(i).level);  fprintf(fr,',%.3f',rob(i,iR));  fprintf(fr,'\n');
end
fclose(fr);
for out = [1 fs], fprintf(out,'\nRobustesse : voir robustness.csv\n'); end
fclose(fs);
save(fullfile(outDir,'all_results_v3.mat'),'R','M','pred','folds','rob','lev','npar','tinf','cfg');
fprintf('\nTermine en %.1f min. Resultats dans : %s\n',toc(t0)/60,outDir);
end

%% ========================================================================
%  ALIGNEMENT, PLIS PAR BLOCS, ROBUSTESSE
%  ========================================================================
function X = prepare(X, yaw, aligned)
% Rayon i emis a l'azimut yaw + 45*i. Apres alignement, la position j du
% vecteur correspond toujours a l'azimut 45*j du batiment.
if ~aligned, return; end
s = mod(round(yaw/45),8);
Z = X;
for i = 0:7
    for v = unique(s)'
        q = find(s==v);
        j = mod(i+v,8);
        Z(q,j+1) = X(q,i+1);
        Z(q,8+11*j+(1:11)) = X(q,8+11*i+(1:11));
    end
end
X = Z;
end

function fold = makeBlockFolds(data, cfg)
% Cellules carrees de cfg.cell m ; toutes les positions d'une cellule sont
% dans le meme pli. Cellules reparties par zone entre les plis.
rng(cfg.seed+1);
cellId = floor(data.Y/cfg.cell);
[~,~,ia] = unique(data.area);
[C,~,ic] = unique([ia cellId],'rows');
fc = zeros(size(C,1),1);  next = 0;
for a = unique(C(:,1))'
    q = find(C(:,1)==a);  q = q(randperm(numel(q)));
    fc(q) = mod(next+(0:numel(q)-1)',cfg.K)+1;
    next = next+numel(q);
end
fold = fc(ic);
end

function lev = robustLevels(cfg)
lev = struct('test',{},'level',{});
for v = cfg.snr,  lev(end+1) = struct('test','distance_snr_dB','level',v); end %#ok<AGROW>
for v = cfg.pLab, lev(end+1) = struct('test','wrong_labels','level',v); end %#ok<AGROW>
for v = cfg.pLab, lev(end+1) = struct('test','missing_labels','level',v); end %#ok<AGROW>
for v = cfg.pYaw, lev(end+1) = struct('test','wrong_heading','level',v); end %#ok<AGROW>
end

function [sse,cnt] = robustness(net, data, te, aligned, c, lev, cfg, k)
% Perturbations appliquees au test uniquement ; memes tirages pour tous les modeles.
n = numel(te);  sse = zeros(numel(lev),1);  cnt = sse;
Psig = mean(mean(data.X(te,data.iDist).^2));
for i = 1:numel(lev)
    rng(cfg.seed + 10000*k + i);
    for q = 1:cfg.rep
        X = data.X(te,:);  yaw = data.yaw(te);  v = lev(i).level;
        switch lev(i).test
            case 'distance_snr_dB'
                X(:,data.iDist) = X(:,data.iDist) + sqrt(Psig/10^(v/10))*randn(n,8);
            case {'wrong_labels','missing_labels'}
                hit = rand(n,8) < v;  neu = randi(11,n,8);
                for j = 1:8
                    cj  = 8+11*(j-1)+(1:11);
                    row = find(hit(:,j));
                    old = X(row,cj)*(1:11)';
                    X(row,cj) = 0;
                    if strcmp(lev(i).test,'wrong_labels')
                        nw  = neu(row,j);
                        same = nw==old;                       % toujours une autre classe
                        nw(same) = mod(nw(same),11)+1;
                        for z = 1:numel(row), X(row(z),cj(nw(z))) = 1; end
                    end
                end
            case 'wrong_heading'
                hit = rand(n,1) < v;  d = 90*randi(3,n,1);
                yaw(hit) = mod(yaw(hit)+d(hit),360);
        end
        X = prepare(X,yaw,aligned);
        e = errDist(predictModel(net,X(:,c)),data.Y(te,:));
        sse(i) = sse(i)+sum(e.^2);  cnt(i) = cnt(i)+n;
    end
end
end

function t = inferenceTime(net, x)
% Temps moyen d'une prediction isolee (ms), apres mise en route
for i = 1:20, predictModel(net,x); end
a = tic;
for i = 1:200, predictModel(net,x); end
t = 1000*toc(a)/200;
end

function n = countParams(net)
p = {'Weights','Bias','Offset','Scale','InputWeights','RecurrentWeights', ...
     'QueryWeights','KeyWeights','ValueWeights','OutputWeights', ...
     'QueryBias','KeyBias','ValueBias','OutputBias'};
n = 0;
for i = 1:numel(net.Layers)
    for j = 1:numel(p)
        if isprop(net.Layers(i),p{j}), n = n + numel(net.Layers(i).(p{j})); end
    end
end
end

function data = loadDataset(csvFile, metaFile, cfg)
% 8 distances /10 m + 8 x 11 one-hot = 96 entrees. L'etiquette "None"
% (aucun impact) est codee par un vecteur nul. Yaw et temps non utilises.
classes = {'Wall_Inner','Wall_Outer','Obstacle','Outer Door','Bathroom Door', ...
           'Child Bedroom Door','Kitchen Door','Inner Door','Door','Untagged','MainCamera'};
C = readCsv(csvFile);
head = C(1,:);  C = C(2:end,:);
expected = {'time','gt_x','gt_z','yaw'};
for i = 0:7, expected = [expected, {sprintf('d_%d',i), sprintf('tag_%d',i)}]; end %#ok<AGROW>
assert(isequal(head,expected),'Colonnes inattendues dans %s',csvFile);
n = size(C,1);
num = @(j) cellfun(@str2double, C(:,j));
data.Y   = [num(2) num(3)];
data.yaw = num(4);
D = zeros(n,8);  S = zeros(n,88);
for i = 0:7
    D(:,i+1) = num(5+2*i) / cfg.dMax;
    [ok,loc] = ismember(C(:,6+2*i), classes);
    known = ok | strcmp(C(:,6+2*i),'None');
    assert(all(known),'Etiquette inconnue dans tag_%d',i);
    for j = find(ok)', S(j, 11*i + loc(j)) = 1; end
end
data.X = [D S];
data.iDist = 1:8;  data.iSem = 9:96;
assert(~any(isnan(data.X(:))) && ~any(isnan(data.Y(:))),'Valeurs manquantes');

T = readCsv(metaFile);
assert(size(T,1)-1 == n,'Le fichier meta ne correspond pas au dataset');
data.area = T(2:end,3);
end

function C = readCsv(file)
txt = strrep(fileread(file), char(13), '');
L = strsplit(strtrim(txt), char(10));
nc = numel(strsplit(L{1},','));
C = cell(numel(L),nc);
for i = 1:numel(L), C(i,:) = strsplit(L{i},',','CollapseDelimiters',false); end
end

function fold = makeFolds(data, cfg)
% Plis stratifies par zone et orientation. Une position revisitee reste
% dans le meme pli que sa premiere visite.
rng(cfg.seed);
[~,first,pos] = unique(data.Y,'rows','first');
[~,~,ia] = unique(data.area(first));
strata = ia*1000 + data.yaw(first);
fp = zeros(numel(first),1);  next = 0;
for s = unique(strata)'
    idx = find(strata==s);  idx = idx(randperm(numel(idx)));
    fp(idx) = mod(next + (0:numel(idx)-1), cfg.K) + 1;
    next = next + numel(idx);
end
fold = fp(pos);
end

function mdl = trainModel(type, X, Y, cfg)
mdl.type = type;
switch type
    case 'GB'     % gradient boosting (LSBoost de MATLAB, pas la bibliotheque XGBoost)
        for j = 1:2
            mdl.m{j} = fitrensemble(X,Y(:,j),'Method','LSBoost', ...
                'NumLearningCycles',cfg.trees,'LearnRate',0.1);
        end
    case 'RF'
        for j = 1:2
            mdl.m{j} = TreeBagger(cfg.trees,X,Y(:,j),'Method','regression');
        end
    case 'KNN'
        mdl.X = X;  mdl.Y = Y;  mdl.K = cfg.knn;
    case 'CNN'    % convolution 1D le long des 8 rayons, 12 canaux par rayon
        layers = [
            imageInputLayer([8 1 12],'Normalization','none','Name','in')
            convolution2dLayer([3 1],64,'Padding','same','Name','c1')
            reluLayer('Name','r1')
            convolution2dLayer([3 1],128,'Padding','same','Name','c2')
            reluLayer('Name','r2')
            fullyConnectedLayer(128,'Name','f1')
            reluLayer('Name','r3')
            dropoutLayer(cfg.dropout,'Name','dr')
            fullyConnectedLayer(2,'Name','out')
            regressionLayer('Name','reg')];
        mdl.net = trainNetwork(toRays(X,'image'),Y,layers,netOptions(cfg));
    case 'LSTM'   % sequence de 8 rayons, 12 valeurs par rayon
        layers = [
            sequenceInputLayer(12,'Name','in')
            lstmLayer(128,'OutputMode','last','Name','lstm')
            dropoutLayer(cfg.dropout,'Name','dr')
            fullyConnectedLayer(2,'Name','out')
            regressionLayer('Name','reg')];
        mdl.net = trainNetwork(toRays(X,'seq'),Y,layers,netOptions(cfg));
    otherwise     % SAIL-Net et variantes d'ablation
        mdl.net = trainNetwork(X,Y,sailGraph(type,size(X,2),cfg),netOptions(cfg));
end
end

function P = predictModel(mdl, X)
switch mdl.type
    case {'GB','RF'}
        P = [predict(mdl.m{1},X) predict(mdl.m{2},X)];
    case 'KNN'
        idx = knnsearch(mdl.X,X,'K',mdl.K);
        P = zeros(size(X,1),2);
        for i = 1:size(X,1), P(i,:) = mean(mdl.Y(idx(i,:),:),1); end
    case 'CNN',  P = predict(mdl.net,toRays(X,'image'));
    case 'LSTM', P = predict(mdl.net,toRays(X,'seq'));
    otherwise,   P = predict(mdl.net,X);
end
P = double(P);
end

function lg = sailGraph(type, F, cfg)
% type : PROP (3 branches + SE) | PROP_ATT (+ attention) | FCN3 (sans SE)
%        SINGLE_SE (1 branche + SE) | FCN_WIDE (1 branche de largeur cfg.Dw, sans SE)
% Projection + LayerNorm (eq. 3) et tete de regression sont communes a
% toutes les variantes ; seuls branches, attention et SE changent.
useAtt = any(strcmp(type,{'PROP_ATT'}));
useSE  = any(strcmp(type,{'PROP','PROP_ATT','SINGLE_SE'}));
nb = 3;  width = cfg.Db;
if any(strcmp(type,{'SINGLE_SE','FCN_WIDE'})), nb = 1; end
if strcmp(type,'FCN_WIDE'), width = cfg.Dw; end

lg = layerGraph();
lg = addLayers(lg,featureInputLayer(F,'Normalization','none','Name','input'));
for i = 1:nb                                             % eq. (1)
    fc = sprintf('fc_b%d',i);  re = sprintf('relu_b%d',i);
    lg = addLayers(lg,fullyConnectedLayer(width,'Name',fc));
    lg = addLayers(lg,reluLayer('Name',re));
    lg = connectLayers(lg,'input',fc);
    lg = connectLayers(lg,fc,re);
end
last = 'relu_b1';
if nb > 1                                                % eq. (2)
    lg = addLayers(lg,concatenationLayer(1,nb,'Name','concat'));
    for i = 1:nb
        lg = connectLayers(lg,sprintf('relu_b%d',i),sprintf('concat/in%d',i));
    end
    last = 'concat';
end
lg = addLayers(lg,fullyConnectedLayer(cfg.D,'Name','proj'));   % eq. (3)
lg = addLayers(lg,layerNormalizationLayer('Name','ln'));
lg = connectLayers(lg,last,'proj');
lg = connectLayers(lg,'proj','ln');
last = 'ln';
if useAtt                                                % eq. (4)-(7)
    lg = addLayers(lg,selfAttentionLayer(cfg.heads,cfg.D,'Name','attn'));
    lg = connectLayers(lg,last,'attn');
    last = 'attn';
end
if useSE                                                 % eq. (8)-(10)
    lg = addLayers(lg,fullyConnectedLayer(cfg.D/cfg.r,'Name','se_fc1'));
    lg = addLayers(lg,reluLayer('Name','se_relu'));
    lg = addLayers(lg,fullyConnectedLayer(cfg.D,'Name','se_fc2'));
    lg = addLayers(lg,sigmoidLayer('Name','se_sig'));
    lg = addLayers(lg,multiplicationLayer(2,'Name','se_mul'));
    lg = connectLayers(lg,last,'se_fc1');
    lg = connectLayers(lg,'se_fc1','se_relu');
    lg = connectLayers(lg,'se_relu','se_fc2');
    lg = connectLayers(lg,'se_fc2','se_sig');
    lg = connectLayers(lg,last,'se_mul/in1');
    lg = connectLayers(lg,'se_sig','se_mul/in2');
    last = 'se_mul';
end
lg = addLayers(lg,fullyConnectedLayer(cfg.headWidth,'Name','head_fc'));   % eq. (11)
lg = addLayers(lg,reluLayer('Name','head_relu'));
lg = addLayers(lg,dropoutLayer(cfg.dropout,'Name','head_drop'));
lg = addLayers(lg,fullyConnectedLayer(2,'Name','out'));
lg = addLayers(lg,regressionLayer('Name','reg'));
lg = connectLayers(lg,last,'head_fc');
lg = connectLayers(lg,'head_fc','head_relu');
lg = connectLayers(lg,'head_relu','head_drop');
lg = connectLayers(lg,'head_drop','out');
lg = connectLayers(lg,'out','reg');
end

function o = netOptions(cfg)
o = trainingOptions('adam','MaxEpochs',cfg.epochs,'MiniBatchSize',cfg.batch, ...
    'InitialLearnRate',cfg.lr,'LearnRateSchedule','piecewise', ...
    'LearnRateDropFactor',cfg.lrDrop,'LearnRateDropPeriod',cfg.lrPeriod, ...
    'Shuffle','every-epoch','ExecutionEnvironment',cfg.env,'Verbose',false);
end

function Z = toRays(X, kind)
% [N x 96] -> 8 rayons x 12 canaux (distance + 11 classes)
n = size(X,1);
A = zeros(8,12,n);
for i = 1:8
    A(i,1,:)    = reshape(X(:,i),[1 1 n]);
    A(i,2:12,:) = reshape(X(:,8+11*(i-1)+(1:11))',[1 11 n]);
end
if strcmp(kind,'image')
    Z = reshape(A,[8 1 12 n]);
else
    Z = cell(n,1);
    for j = 1:n, Z{j} = A(:,:,j)'; end      % 12 x 8 pas
end
end

function e = errDist(P,Y)
e = sqrt(sum((P-Y).^2,2));
end
