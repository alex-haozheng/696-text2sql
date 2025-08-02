import matplotlib.pyplot as plt
import numpy as np

'''CORRECT'''
'''EASY'''

xs = np.arange(1, 8)
# ys = np.array([16.96, 24.80, 28.65, 29.73, 31.82, 33.11, 34.32, 35.00, 36.55, 37.03, 36.82, 37.16])
ys_3b = np.array([0.84, 0.83, 0.83, 0.83, 0.83, 0.83, 0.83])
errors_3b = np.array([0.0585, 0.0604, 0.0583, 0.0581, 0.0587, 0.0578, 0.0590])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

# ys = np.array([5.41, 10.00, 12.84, 14.53, 16.69, 18.85, 19.86, 20.27, 22.03, 23.51, 23.65, 25.00])
ys_1b = np.array([0.87, 0.86, 0.87, 0.85, 0.86, 0.85, 0.86])
errors_1b = np.array([0.0685, 0.0656, 0.0625, 0.0657, 0.0626, 0.0665, 0.0669])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Easy)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-easy-correct.png", bbox_inches='tight', dpi=300)
plt.clf()
'''MEDIUM'''

ys_3b = np.array([0.91, 0.92, 0.91, 0.91, 0.91, 0.91, 0.91])
errors_3b = np.array([0.0352, 0.0278, 0.0345, 0.0338, 0.0333, 0.0328, 0.0332])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

# ys = np.array([5.41, 10.00, 12.84, 14.53, 16.69, 18.85, 19.86, 20.27, 22.03, 23.51, 23.65, 25.00])
ys_1b = np.array([0.86, 0.92, 0.87, 0.89, 0.89, 0.89, 0.90])
errors_1b = np.array([0.0822, 0.0557, 0.0731, 0.0582, 0.0594, 0.0567, 0.0554])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Medium)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-medium-correct.png", bbox_inches='tight', dpi=300)
plt.clf()
'''HARD'''

ys_3b = np.array([0.97, 0.95, 0.95, 0.95, 0.96, 0.96, 0.96])
errors_3b = np.array([0.0215, 0.0301, 0.0284, 0.0293, 0.0255, 0.0263, 0.0261])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

# ys = np.array([5.41, 10.00, 12.84, 14.53, 16.69, 18.85, 19.86, 20.27, 22.03, 23.51, 23.65, 25.00])
ys_1b = np.array([0.84, 0.83, 0.84, 0.83, 0.83, 0.83, 0.84])
errors_1b = np.array([0.1655, 0.1797, 0.1261, 0.1420, 0.1368, 0.1366, 0.1274])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Hard)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-hard-correct.png", bbox_inches='tight', dpi=300)
plt.clf()
'''OVERALL'''

ys_3b = np.array([0.89, 0.89, 0.88, 0.88, 0.88, 0.89, 0.88])
errors_3b = np.array([0.0300, 0.0289, 0.0295, 0.0290, 0.0292, 0.0286, 0.0292])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

# ys = np.array([5.41, 10.00, 12.84, 14.53, 16.69, 18.85, 19.86, 20.27, 22.03, 23.51, 23.65, 25.00])
ys_1b = np.array([0.87, 0.87, 0.87, 0.86, 0.86, 0.86, 0.86])
errors_1b = np.array([0.0498, 0.0449, 0.0428, 0.0436, 0.0420, 0.0435, 0.0431])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Total)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-total-correct.png", bbox_inches='tight', dpi=300)
plt.clf()



'''INCORRECT'''
'''EASY'''

ys_3b = np.array([0.67, 0.67, 0.68, 0.67, 0.68, 0.68, 0.68])
errors_3b = np.array([0.0458, 0.0445, 0.0440, 0.0449, 0.0444, 0.0444, 0.0447])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

ys_1b = np.array([0.63, 0.64, 0.63, 0.63, 0.63, 0.63, 0.63])
errors_1b = np.array([0.0394, 0.0404, 0.0403, 0.0402, 0.0397, 0.0397, 0.0393])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Easy)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-easy-incorrect.png", bbox_inches='tight', dpi=300)
plt.clf()

'''MEDIUM'''

ys_3b = np.array([0.86, 0.85, 0.85, 0.85, 0.86, 0.85, 0.85])
errors_3b = np.array([0.0156, 0.0160, 0.0155, 0.0158, 0.0153, 0.0156, 0.0153])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

ys_1b = np.array([0.80, 0.80, 0.79, 0.79, 0.79, 0.80, 0.79])
errors_1b = np.array([0.0171, 0.0171, 0.0173, 0.0169, 0.0169, 0.0165, 0.0170])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Medium)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-medium-incorrect.png", bbox_inches='tight', dpi=300)
plt.clf()
'''HARD'''

ys_3b = np.array([0.85, 0.86, 0.87, 0.86, 0.86, 0.86, 0.86])
errors_3b = np.array([0.0217, 0.0198, 0.0187, 0.0189, 0.0196, 0.0196, 0.0186])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

ys_1b = np.array([0.83, 0.83, 0.83, 0.82, 0.82, 0.82, 0.82])
errors_1b = np.array([0.0227, 0.0217, 0.0217, 0.0224, 0.0225, 0.0209, 0.0213])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Hard)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-hard-incorrect.png", bbox_inches='tight', dpi=300)
plt.clf()
'''OVERALL'''

ys_3b = np.array([0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80])
errors_3b = np.array([0.0172, 0.0168, 0.0166, 0.0169, 0.0166, 0.0167, 0.0167])
plt.errorbar(xs, ys_3b, yerr=errors_3b, label="Llama-3B",fmt='-o', capsize=3)

# ys = np.array([5.41, 10.00, 12.84, 14.53, 16.69, 18.85, 19.86, 20.27, 22.03, 23.51, 23.65, 25.00])
ys_1b = np.array([0.76, 0.76, 0.75, 0.75, 0.75, 0.75, 0.75])
errors_1b = np.array([0.0162, 0.0163, 0.0165, 0.0163, 0.0162, 0.0160, 0.0161])
plt.errorbar(xs, ys_1b, yerr=errors_1b, label="Llama-1B",fmt='-o', capsize=3)

ax = plt.gca()
ax.set_ylim([0.2, 1])
plt.title("Cosine Similarity vs. Candidate Count for Llama SQL Generation (Total)")
plt.legend(loc='lower right')
plt.xlabel("Number of candidates generated per SQL")
plt.ylabel("Average Cosine Similarity")
plt.grid()
plt.savefig("llama-total-incorrect.png", bbox_inches='tight', dpi=300)
plt.clf()