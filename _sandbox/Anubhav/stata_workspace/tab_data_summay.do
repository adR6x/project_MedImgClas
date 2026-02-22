#delimit ;
** Set working directory to the main folder;
cd "C:\Users\anubh\OneDrive - Duke University\duke_courses\3_sem\675_deep_learning\project_MedImgClas";

local dofilename "tab_data_summary";
local save_dir "_sandbox/Anubhav/stata_workspace/final_project_figures";
local data_dir "_sandbox/Anubhav/stata_workspace/data";

import delimited using "`data_dir'/data.csv", clear;

gen count = 1;

encode findinglabel, gen(labels);

eststo count_table: estpost tabstat count, by(labels) s(count);
esttab count_table, nogap nomtitle nonumber
		title("Summary Statistics \label{tab_summay_stats}");



exit;

esttab using ${tab_summay_stats}, replace nogap nomtitle nonumber ///
		title("Summary Statistics \label{tab_summay_stats}") /// 
		cells("mean(label(Mean) fmt(%9.3g)) sd min(label(Min) fmt(%9.3g)) max(label(Max) fmt(%9.3g))")  ///
		varlabels(Intensity_1 "Earthquake Intensity" ///
			total_expense_365 "Total Spending (NRs.)" ///
			total_edu_expense_365 "Education Spending (NRs.)" ///
			edu_family_head "Family Head Education" ///
			mean_level_school "Average grade enrolled" ///
			children_in_school "\# Enrolled in School" ///
			members_per_household "Family Size" ///
			high_caste "BCN Caste (=1)" ///
		) ///
		prehead("\begin{table}[htbp]\centering"	///
			"\scalebox{1}{"	///
			"\begin{threeparttable}[b]" ///
			"\caption{@title}"	///
			"\begin{tabular}{l*{@span}{c}}"	///
			"\toprule"			///
			"\addlinespace") ///
		postfoot("\bottomrule"	///
			 "\end{tabular}"	///
			 "\begin{tablenotes}"	///
			 "Note: This table summarizes the key variables used in the analysis. The number of observations is slightly below the full sample of 12,056 (approximately 6,000 families surveyed over two years) because families with no members enrolled in school were excluded. Nepali Rupees (NRs.) is reported in ten thousands." ///
			 "\end{tablenotes}"	///				
			 "\end{threeparttable}"	///
			 "}"				///	
			 "\end{table}")