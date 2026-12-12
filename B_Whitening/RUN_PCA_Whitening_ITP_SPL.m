clc; clear; close all;

%% ------------------ PATHS ------------------
SCRIPT_DIR = fileparts(mfilename('fullpath'));
REPO_DIR = fileparts(SCRIPT_DIR);
RAW_DIR = fullfile(REPO_DIR, 'A_FEA_Dataprocess', 'A1_DenseFEA_MATFILE');
OUT_DIR = fullfile(SCRIPT_DIR, 'B_OUTFILE');
if ~exist(OUT_DIR,'dir'); mkdir(OUT_DIR); end


%% ------------------ USER SETTINGS ------------------
Nr        = 28;
p         = 2;
Size_dq2  = 100;     % upsample target
SAVE_HALF = true;
tol0      = 1e-12;
N_CHECK_I   = 20000;
N_CHECK_LAM = 20000;

multiAngle = true;

%% Data load
% ========================================================================
% LOAD RAW (n-grid)
% ========================================================================
tic
load(fullfile(RAW_DIR,'A5_DenseFEA_SYM_ITP81_1_11.mat'));
toc
Idss_In1 = single(MotData.Idss_In1);
Iqss_In1 = single(MotData.Iqss_In1);
Idrs_In1 = single(MotData.Idrs_In1);   
Iqrs_In1 = single(MotData.Iqrs_In1);


if multiAngle==true
    Size_t_raw = 11;
    Size_t1    = 11;
    Thetar_All = single(linspace(0, 360/Nr*pi/180*p, Size_t_raw));
else
    Size_t_raw = 1;
    Size_t1    = 1;
    Thetar_All = 0;
end


Thetar_In1 = Thetar_All(1:Size_t1);
Lamdss1 = MotData.Lamdss_Out1;
Lamqss1 = MotData.Lamqss_Out1;
Lamdrs1 = MotData.Lamdrs_Out1;
Lamqrs1 = MotData.Lamqrs_Out1;
% Te1     = MotData.Te_Out1;
nValid = nnz(~isnan(Lamdss1))
clear MotData

if multiAngle==true
    for th = 2:Size_t1
        tic
        load(fullfile(RAW_DIR, sprintf('A5_DenseFEA_SYM_ITP81_%1d_11.mat', th)));
        toc
        Lamdss1(:,:,:,:,th) = MotData.Lamdss_Out1;
        Lamqss1(:,:,:,:,th) = MotData.Lamqss_Out1;
        Lamdrs1(:,:,:,:,th) = MotData.Lamdrs_Out1;
        Lamqrs1(:,:,:,:,th) = MotData.Lamqrs_Out1;
        % Te1(:,:,:,:,th)     = MotData.Te_Out1;
        nValid = nnz(~isnan(Lamdss1))
        clear MotData
    end
end


%% Interpolation + Generate n^4 grid
% ========================================================================
% Data increase (n-grid)
% ========================================================================

[Idss1g, Iqss1g, Idrs1g, Iqrs1g, Thetar1g] = ndgrid(Idss_In1, Iqss_In1, Idrs_In1, Iqrs_In1, Thetar_In1);
I_Mat_phys = single([Idss1g(:),  Iqss1g(:),  Idrs1g(:),  Iqrs1g(:)]);
Lam_Mat_phys = single([Lamdss1(:), Lamqss1(:), Lamdrs1(:), Lamqrs1(:), Thetar1g(:)]); % [N x 5]I_Mat_phys   = single([Idss1g(:),  Iqss1g(:),  Idrs1g(:),  Iqrs1g(:)]);

Num_lamData = numel(Lam_Mat_phys(:,1));
num_nanITP81 = sum(isnan(Lam_Mat_phys(:,1)));
num_effITP81 = sum(~isnan(Lam_Mat_phys(:,1)));
ratio_effTIP81 = num_effITP81/size(Lam_Mat_phys(:,1),1)*100;


fprintf('(ITP81 결과) 전체 데이터 개수 : %d / nan 데이터 개수 : %d / 유효 데이터 개수 : %d / 유효 데이터 비율 : %.1f %% \n', Num_lamData, num_nanITP81, num_effITP81, ratio_effTIP81)






%% Delete NaN Data
% ========================================================================
% Delete NaN Data
% ========================================================================
valid = all(~isnan(Lam_Mat_phys(:,1)), 2);
Lam_Mat = Lam_Mat_phys(valid,:);
clear Lam_Mat_phys

I_Mat = I_Mat_phys(valid,:);
clear I_Mat_phys

if multiAngle==true
    th_start_half = [1 find(diff(Lam_Mat(:,5)))'+1];
    th_end_half = [find(diff(Lam_Mat(:,5)))' sum(valid)];
else
end



%% Transformation
% ========================================================================
% for lambda(Lam_Mat)
% ========================================================================
% Lam_Mat = Lam_half;
% clear Lam_half
% (A):  Get mean
Mean_Lam = mean(Lam_Mat,1);
% (B):  Apply avg = 0
Lam_Mat = Lam_Mat - ones(size(Lam_Mat,1),1) * Mean_Lam;
% (C):  Get std, apply std = 1
%       Now: lam_s -> lam_n
Std_Lam = sqrt(var(Lam_Mat));
Lam_Mat(:,1) = Lam_Mat(:,1)/Std_Lam(1);
Lam_Mat(:,2) = Lam_Mat(:,2)/Std_Lam(2);
Lam_Mat(:,3) = Lam_Mat(:,3)/Std_Lam(3);
Lam_Mat(:,4) = Lam_Mat(:,4)/Std_Lam(4);
if multiAngle==true
    Lam_Mat(:,5) = Lam_Mat(:,5)/Std_Lam(5);
end
Corr_Lam = corrcoef(Lam_Mat);
% (D):  Get eig_val, vec of cov matrix
Var_Lam = cov(Lam_Mat(:,1:4));
[V_Lam, D_Lam] = eig(Var_Lam);
% (E):  Get White_matrix
%       For: lam_n -> lam_w
W_Lam = diag(1./sqrt(abs(diag(D_Lam)))) * V_Lam';
if multiAngle==true
W_Lam = [W_Lam  zeros(4,1)];
W_Lam = [W_Lam; [zeros(1,4) 1]];
end
% (F):  Apply whitening(left mul)
%       Now: lam_n -> lam_w
Lam_Mat_W = (W_Lam * Lam_Mat')';    % Lam_Mat = [lam1_n, lam2_n, lam3_n, lam4_n, theta_n]: row vector -> col vector, Lam_mat = lam_n
Corr_Lam_W = corrcoef(Lam_Mat_W);
% ==============================
% Temp
% Lam_Mat_W(:,5) = Lam_Mat(:,5);
% ==============================
% (G):  Get post-normalization (-1 1)
% ds_minmax     = [min(Lam_Mat_W(:,1)), max(Lam_Mat_W(:,1))];
% qs_minmax     = [min(Lam_Mat_W(:,2)), max(Lam_Mat_W(:,2))];
% dr_minmax     = [min(Lam_Mat_W(:,3)), max(Lam_Mat_W(:,3))];
% qr_minmax     = [min(Lam_Mat_W(:,4)), max(Lam_Mat_W(:,4))];

ds_minmax     = [min(Lam_Mat_W(:,1)), max(Lam_Mat_W(:,1))];
qs_minmax     = [min(Lam_Mat_W(:,2)), max(Lam_Mat_W(:,2))];
dr_minmax     = [min(Lam_Mat_W(:,3)), max(Lam_Mat_W(:,3))];
qr_minmax     = [min(Lam_Mat_W(:,4)), max(Lam_Mat_W(:,4))];

if multiAngle==true
    Thetar_minmax = [min(Lam_Mat_W(:,5)), max(Lam_Mat_W(:,5))];
end

if multiAngle==true
    PostW = zeros(5,2);
else
    PostW = zeros(4,2);
end
PostW(1,:) = [0.5*(ds_minmax(1)+ds_minmax(2)),         0.5*(ds_minmax(2)-ds_minmax(1))];
PostW(2,:) = [0.5*(qs_minmax(1)+qs_minmax(2)),         0.5*(qs_minmax(2)-qs_minmax(1))];
PostW(3,:) = [0.5*(dr_minmax(1)+dr_minmax(2)),         0.5*(dr_minmax(2)-dr_minmax(1))];
PostW(4,:) = [0.5*(qr_minmax(1)+qr_minmax(2)),         0.5*(qr_minmax(2)-qr_minmax(1))];
if multiAngle==true
PostW(5,:) = [0.5*(Thetar_minmax(1)+Thetar_minmax(2)), 0.5*(Thetar_minmax(2)-Thetar_minmax(1))];
end

% Whitening data centering
Lam_Mat_W = Lam_Mat_W - ones(size(Lam_Mat_W)) * diag(PostW(:,1));

% (H):  Get post-normalization matrix
Lam_Mat_W_Rev = Lam_Mat_W / diag(PostW(:,2));

% (H):  Get post-normalization matrix
%       For: lam_w -> lam_w_post
% if multiAngle==true
% W_Lam_Rev = zeros(5,5);
%         W_Lam_Rev(1,:) = W_Lam(1,:) / PostW(1,2);
%         W_Lam_Rev(2,:) = W_Lam(2,:) / PostW(2,2);
%         W_Lam_Rev(3,:) = W_Lam(3,:) / PostW(3,2);
%         W_Lam_Rev(4,:) = W_Lam(4,:) / PostW(4,2);
%         W_Lam_Rev(5,:) = W_Lam(5,:) / PostW(5,2);
% else
%     W_Lam_Rev = zeros(4,4);
%     W_Lam_Rev(1,:) = W_Lam(1,:) / PostW(1,2);
%     W_Lam_Rev(2,:) = W_Lam(2,:) / PostW(2,2);
%     W_Lam_Rev(3,:) = W_Lam(3,:) / PostW(3,2);
%     W_Lam_Rev(4,:) = W_Lam(4,:) / PostW(4,2);
%     % W_Lam_Rev(5,:) = W_Lam(5,:) / PostW(5,2);
% end
% % (I):  Apply post whitening
% %       Now: lam_w -> lam_w_post
% Lam_Mat_W_Rev = (W_Lam_Rev * Lam_Mat')';



% ==============================
% Temp
% Lam_Mat_W_Rev(:,5)   = Lam_Mat(:,5);
% ==============================
Corr_Lam_W_Rev = corrcoef(Lam_Mat_W_Rev);
% ==============================
% Temp
% I_Mat(:,5) = Lam_Mat_W_Rev(:,5);
% ==============================
if multiAngle==true
    Corr_Lam_W_Check = zeros(5,5,Size_t1);
    for i = 1:Size_t1
        % idx0 = 1 + Size_I^4*(i-1);
        % idx1 = Size_I^4*i;
        % 바꿔
        idx0 = th_start_half(i);
        idx1 = th_end_half(i);
        Corr_Lam_W_Check(:,:,i) = corrcoef(Lam_Mat_W_Rev(idx0:idx1,:));
    end
end
% ========================================================================
% for i(I_mat)
% ========================================================================
% I_Mat = I_half;    
% clear I_half         
% (A):  Get mean
Mean_I = mean(I_Mat,1);
% (B):  Apply avg = 0
I_Mat = I_Mat - Mean_I;
% (C):  Get std, apply std = 1
%       Now: I_s -> I_n
Std_I = sqrt(var(I_Mat));
I_Mat(:,1) = I_Mat(:,1)/Std_I(1);
I_Mat(:,2) = I_Mat(:,2)/Std_I(2);
I_Mat(:,3) = I_Mat(:,3)/Std_I(3);
I_Mat(:,4) = I_Mat(:,4)/Std_I(4);
% (D):  Get eig_vec, val of cov matrix
Var_I = cov(I_Mat);
[V_I, D_I] = eig(Var_I);
% (E):  Get White_matrix
%       For: I_n -> I_w
W_I = diag(1./sqrt(diag(D_I))) * V_I';
% (F):  Apply whitening(left mul)
%       Now: lam_n -> lam_w
% I_Mat_W = I_Mat * W_I.';   
% I_Mat_W mul direction!!
I_Mat_W = (W_I * I_Mat')';
% assert(ptr-1 == nHalf, 'ptr mismatch: pooled rows != nHalf');
% assert(th_start_half(1) == 1, 'th_start_half(1) must be 1');
% assert(th_end_half(end) == nHalf, 'th_end_half(end) must equal nHalf');
% assert(size(Lam_Mat_W_Rev,1) == nHalf, 'Lam_Mat_W_Rev row mismatch');
% assert(size(I_Mat_W,1) == nHalf, 'I_Mat_W row mismatch');
%% Export
% ========================================================================
% Save
% ========================================================================

if multiAngle==true
    Size_I = Size_dq2;   
    for i = 1:Size_t1
        tic
        % idx0 = 1 + (i-1)*Size_I^4;
        % idx1 = i*Size_I^4;
        idx0 = th_start_half(i);
        idx1 = th_end_half(i);
        % training, inference data
        MotData.Lam_Mat = Lam_Mat_W_Rev(idx0:idx1, 1:4); % post_whitened lam_w_post: whitening + (-1~1 scaling)
        MotData.I_Mat   = I_Mat_W(idx0:idx1, :);
        
        % post_whitening matrix for lam_s
        MotData.W_Lam   = W_Lam;
        MotData.PostW   = PostW;
        % de-whitening matrix for i
        MotData.W_I     = inv(W_I);        
        MotData.Std_Lam = Std_Lam;
        MotData.Std_I   = Std_I;
        MotData.Mean_Lam = Mean_Lam;
        MotData.Mean_I   = Mean_I;
        MotData.Idss_In1   = Idss_In1;
        MotData.Iqss_In1   = Iqss_In1;
        MotData.Idrs_In1   = Idrs_In1;
        MotData.Iqrs_In1   = Iqrs_In1;
        MotData.Thetar_In1 = Thetar_In1;
        save(fullfile(OUT_DIR, sprintf('Data_HD_ML_White_Normal_COMBINE_%1d.mat', i)), ...
         'MotData','-v7');
        clear MotData
        toc
    end
else
    Size_I = Size_dq2;   
    for i = 1:Size_t1
        tic
        % idx0 = 1 + (i-1)*Size_I^4;
        % idx1 = i*Size_I^4;
        % idx0 = th_start_half(i);
        % idx1 = th_end_half(i);
        % training, inference data
        MotData.Lam_Mat = Lam_Mat_W_Rev(:, 1:4); % post_whitened lam_w_post: whitening + (-1~1 scaling)
        MotData.I_Mat   = I_Mat_W(:, :);

        % post_whitening matrix for lam_s
        MotData.W_Lam   = W_Lam;
        MotData.PostW   = PostW;
        % de-whitening matrix for i
        MotData.W_I     = inv(W_I);        
        MotData.Std_Lam = Std_Lam;
        MotData.Std_I   = Std_I;
        MotData.Mean_Lam = Mean_Lam;
        MotData.Mean_I   = Mean_I;
        MotData.Idss_In1   = Idss_In1;
        MotData.Iqss_In1   = Iqss_In1;
        MotData.Idrs_In1   = Idrs_In1;
        MotData.Iqrs_In1   = Iqrs_In1;
        MotData.Thetar_In1 = Thetar_In1;
        save(fullfile(OUT_DIR, sprintf('Data_HD_ML_White_Normal_COMBINE_%1d.mat', i)), ...
            'MotData','-v7');
        clear MotData
        toc
    end
end

