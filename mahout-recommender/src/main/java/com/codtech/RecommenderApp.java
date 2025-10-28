package com.codtech;

import java.io.File;
import java.util.List;

import org.apache.mahout.cf.taste.eval.*;
import org.apache.mahout.cf.taste.common.TasteException;
import org.apache.mahout.cf.taste.impl.eval.AverageAbsoluteDifferenceRecommenderEvaluator;
import org.apache.mahout.cf.taste.impl.model.file.*;
import org.apache.mahout.cf.taste.impl.neighborhood.*;
import org.apache.mahout.cf.taste.impl.recommender.*;
import org.apache.mahout.cf.taste.impl.similarity.*;
import org.apache.mahout.cf.taste.model.*;
import org.apache.mahout.cf.taste.neighborhood.*;
import org.apache.mahout.cf.taste.recommender.*;
import org.apache.mahout.cf.taste.similarity.*;

public class RecommenderApp {

    public static void main(String[] args) throws Exception {
        // Path to CSV (userID,itemID,preference)
        String path = "data/ratings.csv";
        DataModel model = new FileDataModel(new File(path));

        System.out.println("=== User-Based Recommender ===");
        runUserBased(model);

        System.out.println("\n=== Item-Based Recommender ===");
        runItemBased(model);

        System.out.println("\n=== Quick Evaluation (User-based) ===");
        evaluateRecommender(model);
    }

    private static void runUserBased(DataModel model) throws Exception {
        // similarity: Pearson Correlation
        UserSimilarity similarity = new PearsonCorrelationSimilarity(model);
        // neighborhood: nearest 2 users (for small sample)
        UserNeighborhood neighborhood = new NearestNUserNeighborhood(2, similarity, model);
        Recommender recommender = new GenericUserBasedRecommender(model, neighborhood, similarity);

        // Print recommendations for a few users
        int[] usersToRecommend = {1, 2, 3, 5};
        for (int userId : usersToRecommend) {
            List<RecommendedItem> recs = recommender.recommend(userId, 3);
            System.out.println("User " + userId + " recommendations:");
            if (recs.isEmpty()) {
                System.out.println("  (no recommendations)");
            } else {
                for (RecommendedItem ri : recs) {
                    System.out.printf("  item=%d, value=%.4f\n", ri.getItemID(), ri.getValue());
                }
            }
        }
    }

    private static void runItemBased(DataModel model) throws Exception {
        ItemSimilarity itemSimilarity = new LogLikelihoodSimilarity(model);
        Recommender itemRecommender = new GenericItemBasedRecommender(model, itemSimilarity);

        int[] usersToRecommend = {1, 2, 3, 5};
        for (int userId : usersToRecommend) {
            List<RecommendedItem> recs = itemRecommender.recommend(userId, 3);
            System.out.println("User " + userId + " item-based recs:");
            if (recs.isEmpty()) {
                System.out.println("  (no recommendations)");
            } else {
                for (RecommendedItem ri : recs) {
                    System.out.printf("  item=%d, value=%.4f\n", ri.getItemID(), ri.getValue());
                }
            }
        }
    }

    private static void evaluateRecommender(DataModel model) throws Exception {
        RecommenderEvaluator evaluator = new AverageAbsoluteDifferenceRecommenderEvaluator();
        RecommenderBuilder builder = new RecommenderBuilder() {
            @Override
            public Recommender buildRecommender(DataModel dataModel) throws TasteException {
                UserSimilarity similarity = new PearsonCorrelationSimilarity(dataModel);
                UserNeighborhood neighborhood = new NearestNUserNeighborhood(2, similarity, dataModel);
                return new GenericUserBasedRecommender(dataModel, neighborhood, similarity);
            }
        };

        // trainPercentage=0.7, evaluationPercentage=1.0 (use all test points from hold-out)
        double score = evaluator.evaluate(builder, null, model, 0.9, 1.0);
        System.out.printf("Average absolute difference (lower is better): %.4f\n", score);
    }
}
