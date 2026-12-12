function A3_A4_A5_Dataprocess_ITP_SPL(angleIndex)
% Generate forward ITP55 and symmetry-filtered ITP81 FEA maps for a slice.
% The original project used the same interpolation for slices 1 through 10.
% The report uses slice 1 as the 0-degree slice.
validateattributes(angleIndex, {'numeric'}, {'scalar', 'integer', '>=', 1, '<=', 10});

baseDir = fileparts(mfilename('fullpath'));
sliceDir = fullfile(baseDir, sprintf('thetarm_%d_10', angleIndex));
dummyDir = fullfile(sliceDir, 'A2_Tabfile');
dfeaDir = fullfile(sliceDir, 'A3_DenseFEA_Result');
procDir = fullfile(sliceDir, 'A4_DenseFEA_Process');
matDir = fullfile(baseDir, 'A1_DenseFEA_MATFILE');

flagsPath = fullfile(dummyDir, 'A2_LFA_filtered_data_for_tab.csv');
feaPath = fullfile(dfeaDir, sprintf('A3_DenseFEA_thetaPU_%d_10_Data.csv', angleIndex));
assert(isfile(flagsPath), 'Missing dummy flags: %s', flagsPath);
assert(isfile(feaPath), 'Missing FEA data: %s', feaPath);
if ~isfolder(procDir); mkdir(procDir); end
if ~isfolder(matDir); mkdir(matDir); end

%(1) 해석 결과 후처리 (더미제거)
%(1.1) CSV 파일 읽어오기
a2 = readtable(flagsPath);

%(1.2) 더미 플래그 불러오기
dummy_flg = a2.dummy;


%(1.3) 해석 결과 데이터 불러오기
b1 = readtable(feaPath);
assert(height(a2) == height(b1), 'The dummy flags and FEA exports must have matching rows.');

idss_vec = b1.Idss_Bias__;
iqss_vec = b1.Iqss_Bias__;
idrs_vec = b1.Idrs_Bias__;
iqrs_vec = b1.Iqrs_Bias__;

lamdss_vec = b1.Lamdss_Wb_;
lamqss_vec = b1.Lamqss_Wb_;
lamdrs_vec = b1.Lamdrs_Wb_;
lamqrs_vec = b1.Lamqrs_Wb_;

fprintf('size of A2, A3 Data : %d, %d  *같아야 정상\n',numel(dummy_flg), numel(idss_vec));
fprintf('전체 원소 개수 : %d, Dummy조건 개수 : %d, 정상 원소 개수 : %d \n',numel(dummy_flg), sum(dummy_flg==1), sum(dummy_flg==0));

%(1.4) 해석 결과에서 더미조건 및 결과 제거 (A3 --> A4)
idss_delDum = idss_vec(dummy_flg(:)~=1);
iqss_delDum = iqss_vec(dummy_flg(:)~=1);
idrs_delDum = idrs_vec(dummy_flg(:)~=1);
iqrs_delDum = iqrs_vec(dummy_flg(:)~=1);

lamdss_delDum = lamdss_vec(dummy_flg(:)~=1);
lamqss_delDum = lamqss_vec(dummy_flg(:)~=1);
lamdrs_delDum = lamdrs_vec(dummy_flg(:)~=1);
lamqrs_delDum = lamqrs_vec(dummy_flg(:)~=1);

fprintf('더미 제거 전 원소 개수 : %d, 더미 제거 후 원소 개수 : %d \n',numel(lamdss_vec), numel(lamdss_delDum));


%(1.5) 데이터 csv 파일로 저장
colVec = table(idss_delDum(:), iqss_delDum(:), idrs_delDum(:), iqrs_delDum(:), ...
    lamdss_delDum(:), lamqss_delDum(:), lamdrs_delDum(:), lamqrs_delDum(:), ...
    'VariableNames', {'idss_A','iqss_A','idrs_A','iqrs_A', 'Lamdss_Wb','Lamqss_Wb','Lamdrs_Wb','Lamqrs_Wb'});

writetable(colVec, fullfile(procDir,'A4_DenseFEA_delDummy.csv'));



%% (2) 더미 제거 후 4차원 격자 구성

valid = ~isnan(idss_delDum) & ~isnan(iqss_delDum) & ...
    ~isnan(idrs_delDum) & ~isnan(iqrs_delDum);

%(2.1) 열벡터 --> 4차원 데이터 변환
[idss_ax, ~, idx_ds] =  unique(idss_delDum(valid));
[iqss_ax, ~, idx_qs] =  unique(iqss_delDum(valid));
[idrs_ax, ~, idx_dr] =  unique(idrs_delDum(valid));
[iqrs_ax, ~, idx_qr] =  unique(iqrs_delDum(valid));

idss_ax = [idss_ax; iqss_ax(end)];      %데이터가 없는 열은 삭제되기 때문에 필요시 주석처리 하거나 해제해야함
% idrs_ax = [iqrs_ax(1); idrs_ax];      


sz = [numel(idss_ax), numel(iqss_ax), numel(idrs_ax), numel(iqrs_ax)];  % 4차원 배열 크기 생성
idx = sub2ind(sz, idx_ds, idx_qs, idx_dr, idx_qr);

ax_4d = {idss_ax, iqss_ax, idrs_ax, iqrs_ax};

lamdss_4d = nan(sz);    lamdss_4d(idx) = lamdss_delDum(valid); 
lamqss_4d = nan(sz);    lamqss_4d(idx) = lamqss_delDum(valid);
lamdrs_4d = nan(sz);    lamdrs_4d(idx) = lamdrs_delDum(valid);
lamqrs_4d = nan(sz);    lamqrs_4d(idx) = lamqrs_delDum(valid);
valData = ~isnan(lamdss_4d(:));
valData_4d = nan(sz);   valData_4d(idx) = valData(valData==1);   %데이터가 남은 격자도 보간할 예정


%% (3.0) nan 영역 채우기

for k = 1:4
    if sz(k) > 1
        lamdss_4d = fillmissing(lamdss_4d, 'linear', k, 'SamplePoints', ax_4d{k},'EndValues', 'nearest');
        lamqss_4d = fillmissing(lamqss_4d, 'linear', k, 'SamplePoints', ax_4d{k},'EndValues', 'nearest');
        lamdrs_4d = fillmissing(lamdrs_4d, 'linear', k, 'SamplePoints', ax_4d{k},'EndValues', 'nearest');
        lamqrs_4d = fillmissing(lamqrs_4d, 'linear', k, 'SamplePoints', ax_4d{k},'EndValues', 'nearest');
    end
end

%% 업스케일링 (25,25,19,19 --> 55,55,55,55)

%(3.1) 보간 기준 정의
n=55;

idss_rated = 8.3*sqrt(2);

idqss_max = 23.1429; %Apk
idqss_min = -23.1429; %Apk
idqrs_max = 1851.4286;
idqrs_min = -1851.4286;

%(3.2) 보간할 격자 생성
idss_ax55 = linspace(idqss_min, idqss_max, n)';
iqss_ax55 = linspace(idqss_min, idqss_max, n)';
idrs_ax55 = linspace(idqrs_min, idqrs_max, n)';
iqrs_ax55 = linspace(idqrs_min, idqrs_max, n)';

G = {idss_ax, iqss_ax, idrs_ax, iqrs_ax};
Q = {idss_ax55, iqss_ax55, idrs_ax55, iqrs_ax55};
R = {idss_rated, 0, 0, 0};

%(3.3) 보간 시작
Fm = griddedInterpolant(G, lamdss_4d, 'spline', 'none');
lamdss_m55 = Fm(Q);
lamdss_rated = Fm(R);

Fm = griddedInterpolant(G, lamqss_4d, 'spline', 'none');
lamqss_m55 = Fm(Q);
lamqss_rated = Fm(R);

Fm = griddedInterpolant(G, lamdrs_4d, 'spline', 'none');
lamdrs_m55 = Fm(Q);
lamdrs_rated = Fm(R);

Fm = griddedInterpolant(G, lamqrs_4d, 'spline', 'none');
lamqrs_m55 = Fm(Q);
lamqrs_rated = Fm(R);

Fm = griddedInterpolant(G, valData_4d, 'linear', 'none');
valData_m55 = Fm(Q);


lamss_rated = sqrt(lamdss_rated^2+lamqss_rated^2);
lamrs_rated = sqrt(lamdrs_rated^2+lamqrs_rated^2);

Mag_lamss = sqrt(lamdss_m55.^2+lamqss_m55.^2);
Mag_lamrs = sqrt(lamdrs_m55.^2+lamqrs_m55.^2);

passIdx = (Mag_lamss <= lamss_rated) & (Mag_lamrs <= lamrs_rated);

lamdss_m55(~passIdx) = NaN;
lamqss_m55(~passIdx) = NaN;
lamdrs_m55(~passIdx) = NaN;
lamqrs_m55(~passIdx) = NaN;

% 대칭 조건을 적용하여 유효하지 않은 보간 결과 제거
passIdx = (valData_m55 >= 0.999);
lamdss_m55(~passIdx) = NaN;
lamqss_m55(~passIdx) = NaN;
lamdrs_m55(~passIdx) = NaN;
lamqrs_m55(~passIdx) = NaN;


%(3.9) 데이터 mat 파일로 저장
MotData.Idss_In1 = idss_ax55;
MotData.Iqss_In1 = iqss_ax55;
MotData.Idrs_In1 = idrs_ax55;
MotData.Iqrs_In1 = iqrs_ax55;
MotData.Lamdss_Out1 = lamdss_m55;
MotData.Lamqss_Out1 = lamqss_m55;
MotData.Lamdrs_Out1 = lamdrs_m55;
MotData.Lamqrs_Out1 = lamqrs_m55;
save(fullfile(matDir, sprintf('A5_DenseFEA_ITP55_%d_11.mat', angleIndex)), 'MotData', '-v7.3');



%% (3) 데이터 업스케일링 (25,25,19,19 --> 81,81,81,81)

%(3.1) 보간 기준 정의
n=81;

idqss_max = 23.1429; %Apk
idqss_min = -23.1429; %Apk
idqrs_max = 1851.4286;
idqrs_min = -1851.4286;

%(3.2) 보간할 격자 생성
idss_ax81 = linspace(idqss_min, idqss_max, n)';
iqss_ax81 = linspace(idqss_min, idqss_max, n)';
idrs_ax81 = linspace(idqrs_min, idqrs_max, n)';
iqrs_ax81 = linspace(idqrs_min, idqrs_max, n)';


G = {idss_ax, iqss_ax, idrs_ax, iqrs_ax};

Q = {idss_ax81, iqss_ax81, idrs_ax81, iqrs_ax81};


%(3.3) 보간 시작
Fm = griddedInterpolant(G, lamdss_4d, 'spline', 'none');
lamdss_m81 = Fm(Q);
lamdss_rated = Fm(R);

Fm = griddedInterpolant(G, lamqss_4d, 'spline', 'none');
lamqss_m81 = Fm(Q);
lamqss_rated = Fm(R);

Fm = griddedInterpolant(G, lamdrs_4d, 'spline', 'none');
lamdrs_m81 = Fm(Q);
lamdrs_rated = Fm(R);

Fm = griddedInterpolant(G, lamqrs_4d, 'spline', 'none');
lamqrs_m81 = Fm(Q);
lamqrs_rated = Fm(R);

Fm = griddedInterpolant(G, valData_4d, 'linear', 'none');
valData_m81 = Fm(Q);

lamss_rated = sqrt(lamdss_rated^2+lamqss_rated^2);
lamrs_rated = sqrt(lamdrs_rated^2+lamqrs_rated^2);

Mag_lamss = sqrt(lamdss_m81.^2+lamqss_m81.^2);
Mag_lamrs = sqrt(lamdrs_m81.^2+lamqrs_m81.^2);

passIdx = (Mag_lamss <= lamss_rated) & (Mag_lamrs <= lamrs_rated);

lamdss_m81(~passIdx) = NaN;
lamqss_m81(~passIdx) = NaN;
lamdrs_m81(~passIdx) = NaN;
lamqrs_m81(~passIdx) = NaN;

passIdx = (lamdrs_m81 >= 0*lamrs_rated) & (lamqrs_m81 >= 0*lamrs_rated);

lamdss_m81(~passIdx) = NaN;
lamqss_m81(~passIdx) = NaN;
lamdrs_m81(~passIdx) = NaN;
lamqrs_m81(~passIdx) = NaN;

% 대칭 조건을 적용하여 유효하지 않은 보간 결과 제거
passIdx = (valData_m81 >= 0.999);
lamdss_m81(~passIdx) = NaN;
lamqss_m81(~passIdx) = NaN;
lamdrs_m81(~passIdx) = NaN;
lamqrs_m81(~passIdx) = NaN;



Num_lamData = numel(lamdss_m81);
Num_nanData = nnz(isnan(lamdss_m81));
Num_feaData = nnz(~isnan(lamdss_m81));
ratio_effData = Num_feaData/Num_lamData *100;
fprintf('(ITP81 결과) 전체 데이터 개수 : %d / nan 데이터 개수 : %d / 유효 데이터 개수 : %d / 유효 데이터 비율 : %.1f %% \n', Num_lamData, Num_nanData, Num_feaData, ratio_effData)

%(3.9 데이터 mat 파일로 저장
MotData.Idss_In1 = idss_ax81;
MotData.Iqss_In1 = iqss_ax81;
MotData.Idrs_In1 = idrs_ax81;
MotData.Iqrs_In1 = iqrs_ax81;
MotData.Lamdss_Out1 = lamdss_m81;
MotData.Lamqss_Out1 = lamqss_m81;
MotData.Lamdrs_Out1 = lamdrs_m81;
MotData.Lamqrs_Out1 = lamqrs_m81;
save(fullfile(matDir, sprintf('A5_DenseFEA_SYM_ITP81_%d_11.mat', angleIndex)), 'MotData', '-v7.3');
end
