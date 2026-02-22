#delimit ;
** Set working directory to the main folder
cd "C:\Users\anubh\OneDrive - Duke University\duke_courses\3_sem\675_deep_learning\project_MedImgClas";

local dofilename "fig_perf_cnn";
local save_dir "_sandbox/Anubhav/stata_workspace/final_project_figures";

local cnn_model_1 "baseline_cv";
local cnn_model_2 "asl_cv";
local cnn_model_3 "moex_asl_cv";
local cnn_model_4 "manifold_asl_cv";

foreach i in 1 2 3 4 {;
	if `i' == 1 {;
		import delimited "`cnn_model_`i''/evaluation.txt", clear;
		gen type = "five_fold" in 1/5;
		replace type = "final" if mi(type);
		gen model = "`cnn_model_`i''";
		gen model_number = `i';
		drop if mi(v2);
		
		tempfile combined_data;
		save `combined_data', replace;
	};
	else {;
		import delimited "`cnn_model_`i''/evaluation.txt", clear;
		gen type = "five_fold" in 1/5;
		replace type = "final" if mi(type);
		gen model = "`cnn_model_`i''";
		gen model_number = `i';
		drop if mi(v2);
		
		append using `combined_data', force;
		save `combined_data', replace;
	};
};

sort model_number type v1;

preserve;
	keep if type == "final";

	** Generate x-value for bar plot;
	local count = 1;
	local value = 1;
	local bar_gap = 1;
	gen x = .;
	levelsof v1,            local(accu_measures);
	return list;
	forvalues model = 1/4 {;
			foreach measures in `accu_measures' {;
					replace x = `value' if  model_number == `model' 
											& v1 == "`measures'";
					if "`measures'" == "AUPR" {;
						** Label for x_axis;
						if `model' == 1 {;
							local x_axis_label "`x_axis_label' `value' "CNN, BCE"";
						};
						else if `model' == 2 {;
							local x_axis_label "`x_axis_label' `value' "CNN, ASL"";
						};
						else if `model' == 3 {;
							local x_axis_label "`x_axis_label' `value' "CNN, ASL,MoEx"";
						};
						else if `model' == 4 {;
							local x_axis_label "`x_axis_label' `value' "CNN, ASL,ManiFold"";
						};
					};
					local value = `value' + 1;
			};
			local value = `value' + `bar_gap';
	};

	twoway  		(bar v2 x if v1 =="ACC", fc("165 165 207") lc("38 67 120") lw(medthin))
					(bar v2 x if v1 =="AUPR" , fc("112 173 71") lc("84 130 53") lw(medthin))
					(bar v2 x if v1 =="AUROC", fc("208 206 206") lc(grey) lw(medthin))
					(bar v2 x if v1 =="F1", fc("249 229 213") lc("229 124 37") lw(medthin)),
					name(fig_perf_cnn_final, replace)
					ytitle("Accuracy Measures")
					xtitle("")
					xlabel(`x_axis_label', custom noticks nogrid labgap(*2.5) labsize(small))
					leg(pos(6) order(1 "ACC" 2 "AUPR" 3 "AUROC" 4 "F1") rows(1) size(small) symxsize(*.5))
					xsize(6) ysize(5);
	graph export `save_dir'/fig_perf_cnn_final.png, as(png) name(fig_perf_cnn_final) replace;
restore;
local x_axis_label;
preserve;
	keep if type == "five_fold";

	** Generate x-value for bar plot;
	local count = 1;
	local value = 1;
	local bar_gap = 1;
	gen x = .;
	levelsof v1,            local(accu_measures);
	return list;
	forvalues model = 1/4 {;
			foreach measures in `accu_measures' {;
					replace x = `value' if  model_number == `model' 
											& v1 == "`measures'";
					if "`measures'" == "AUPR" {;
						** Label for x_axis;
						if `model' == 1 {;
							local x_axis_label "`x_axis_label' `value' "CNN, BCE"";
						};
						else if `model' == 2 {;
							local x_axis_label "`x_axis_label' `value' "CNN, ASL"";
						};
						else if `model' == 3 {;
							local x_axis_label "`x_axis_label' `value' "CNN, ASL,MoEx"";
						};
						else if `model' == 4 {;
							local x_axis_label "`x_axis_label' `value' "CNN, ASL,ManiFold"";
						};
					};
					local value = `value' + 1;
			};
			local value = `value' + `bar_gap';
	};

	twoway  		(bar v2 x if v1 =="ACC", fc("165 165 207") lc("38 67 120") lw(medthin))
					(bar v2 x if v1 =="AUPR" , fc("112 173 71") lc("84 130 53") lw(medthin))
					(bar v2 x if v1 =="AUROC", fc("208 206 206") lc(grey) lw(medthin))
					(bar v2 x if v1 =="F1", fc("249 229 213") lc("229 124 37") lw(medthin)),
					name(fig_perf_cnn_folds, replace)
					ytitle("Accuracy Measures")
					xtitle("")
					xlabel(`x_axis_label', custom noticks nogrid labgap(*2.5) labsize(small))
					leg(pos(6) order(1 "ACC" 2 "AUPR" 3 "AUROC" 4 "F1") rows(1) size(small) symxsize(*.5))
					xsize(6) ysize(5);
	graph export `save_dir'/fig_perf_cnn_folds.png, as(png) name(fig_perf_cnn_folds) replace;
restore;
exit;